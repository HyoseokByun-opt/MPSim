"""Structure generation on an NVIDIA GPU (5.16.0): the clump relaxation of generate.clump_pack in Taichi.

generate._relax_step (Numba, every CPU core) moves each particle by the pushes of its overlaps, one steepest-descent
step at a time, while clump_pack grows the particles; dense packings spend most of their generation there (17,905
spheres at 60 vol%: about 230 steps a second on 14 cores, and tens of thousands of steps near the loading). The
kernels below are that step - the same sub-spheres, the same one or two cell grids, the same pushes, torques and
rigid-body moves - written for Taichi, which compiles them for an NVIDIA GPU (CUDA, any compute capability Taichi
supports) or for the CPU.

The result of a step does not depend on the order the threads run in: every particle sums the pushes on its own
sub-spheres (no two threads write one particle), the members of a cell are read in the order generate's linked lists
give them (descending number), and the only global quantity of a step is a maximum. The grid of a round is set on the
host from the sizes, as in _relax_step. The CPU build of the same kernels is what the self-test runs on a computer
without a GPU; on a GPU, a short relaxation is compared with the Numba step before the first use (self_check).
"""
# (no "from __future__ import annotations": Taichi reads the kernels' type annotations as objects)
import math
import os
import time

import numpy as np

GPU_MIN_SUB = 3000        # sub-spheres, at least, for the GPU (below, the launches cost more than the step)
CHUNK = 256               # cells summed by one thread in the prefix sum
CHECK_TOL = 1e-6          # self-check: largest move difference against the Numba step, relative to the size

_RF = {}                  # the relaxation's fields and kernels in the running Taichi program, by capacity
_JF = {}                  # the jamming's
_STATE = {"mode": "auto", "checked": None, "why": "", "said": None}


def set_mode(mode):
    """'auto' (the GPU when one answers and passes the check), 'off' (the Numba step), or 'cpu' (the Taichi kernels
    on the CPU - for the checks on a computer without a GPU)."""
    _STATE["mode"] = mode if mode in ("auto", "off", "cpu") else "auto"


def _mode():
    env = (os.environ.get("MPSIM_GEN_GPU") or "").strip().lower()
    return env if env in ("auto", "off", "cpu") else _STATE["mode"]


def _arch(log=None):
    """The Taichi backend for the generator: 'cuda', 'x64' (asked for, 'cpu'), or None."""
    from .solvers import suspension as SU
    mode = _mode()
    if mode == "off":
        return None
    if mode == "auto" and SU.cuda_device_count() == 0:
        return None                     # no NVIDIA GPU: Taichi is not started for nothing (the driver is asked)
    try:
        got = SU.init_backend("cpu" if mode == "cpu" else "auto", None)
    except Exception as e:                                     # noqa: BLE001
        _STATE["why"] = f"Taichi did not start: {e}"
        return None
    if mode == "cpu":
        return got
    return got if got == "cuda" else None


def _cap(x, lo):
    """A capacity: the power of two at or above x, at least lo (each size of fields is compiled once and kept)."""
    return int(max(lo, 1 << int(math.ceil(math.log2(max(int(x), 1))))))


def _prog():
    import taichi as ti
    return id(ti.lang.impl.get_runtime().prog)


def _put(field, a, n):
    """The first n rows of a field from a (the rest left as they are)."""
    full = np.zeros(field.shape, dtype=np.float64 if field.dtype == __import__("taichi").f64 else np.int32)
    a = np.asarray(a)
    if n:
        full[:n] = a[:n]
    field.from_numpy(full)


class _RelaxFields:
    """The fields and the kernels of the clump relaxation for up to nc particles, mc sub-spheres, cc cells, tc
    template sub-spheres, nt templates and np_ phases. Every step is one launch without arguments: launching a
    Taichi kernel costs about 0.04 ms per array argument on top of its 0.2 ms, and a step with its 36 arrays as
    arguments spent more time in the launch than a GPU needs for the step."""

    def __init__(self, nc, mc, cc, tc, nt, np_):
        import taichi as ti
        f64, i32 = ti.f64, ti.i32
        self.caps = (nc, mc, cc, tc, nt, np_)
        fb = ti.FieldsBuilder()

        def fld(dt, shape):
            f = ti.field(dt)
            fb.dense(ti.ij if isinstance(shape, tuple) and len(shape) == 2 else
                     (ti.ijk if isinstance(shape, tuple) and len(shape) == 3 else ti.i), shape).place(f)
            return f
        C = fld(f64, (nc, 3))
        Rm = fld(f64, (nc, 3, 3))
        s = fld(f64, nc)
        gap = fld(f64, nc)
        max_move = fld(f64, nc)
        rgv = fld(f64, nc)
        rcap = fld(f64, nc)
        wmax = fld(f64, nc)
        F = fld(f64, (nc, 3))
        T = fld(f64, (nc, 3))
        tpl = fld(i32, nc)
        ph = fld(i32, nc)
        rotmode = fld(i32, nc)
        ncon = fld(i32, nc)
        soff = fld(i32, nc + 1)
        wpos = fld(f64, (mc, 3))
        wrad = fld(f64, mc)
        wown = fld(i32, mc)
        cellof = fld(i32, mc)
        corder = fld(i32, mc)
        ccount = fld(i32, cc)
        cfill = fld(i32, cc)
        cstart = fld(i32, cc)
        part = fld(i32, cc // CHUNK + 1)
        tq = fld(f64, (tc, 3))
        tr = fld(f64, tc)
        toff = fld(i32, nt)
        tcnt = fld(i32, nt)
        same_ok = fld(i32, np_)
        gp = fld(f64, 16)
        gi = fld(i32, 16)
        worst = fld(f64, 1)
        self.tree = fb.finalize()
        self.f = dict(C=C, Rm=Rm, s=s, gap=gap, max_move=max_move, rgv=rgv, rcap=rcap, tpl=tpl, ph=ph,
                      rotmode=rotmode, soff=soff, tq=tq, tr=tr, toff=toff, tcnt=tcnt, same_ok=same_ok, gp=gp, gi=gi)

        @ti.func
        def push_one(i, C: ti.template(), ph: ti.template(), same_ok: ti.template(), soff: ti.template(),
                     wpos: ti.template(), wrad: ti.template(), wown: ti.template(), cstart: ti.template(),
                     ccount: ti.template(), corder: ti.template(), gp: ti.template(), gi: ti.template(), centre_push,
                     Wt, F: ti.template(), T: ti.template(), ncon: ti.template(), wmax: ti.template(),
                     worst: ti.template()):
            """The pushes and turn of particle i from the overlaps of its sub-spheres (generate._relax_step)."""
            L = gp[0]
            Lz = gp[1]
            f0 = 0.0
            f1 = 0.0
            f2 = 0.0
            t0 = 0.0
            t1 = 0.0
            t2 = 0.0
            cnt = 0
            worst_i = 0.0
            pi = ph[i]
            for a in range(soff[i], soff[i + 1]):
                x = wpos[a, 0] % L
                y = wpos[a, 1] % L
                z = wpos[a, 2] % Lz
                ra0 = wpos[a, 0] - C[i, 0]
                ra1 = wpos[a, 1] - C[i, 1]
                ra2 = wpos[a, 2] - C[i, 2]
                ra0 -= L * ti.floor(ra0 / L + 0.5)
                ra1 -= L * ti.floor(ra1 / L + 0.5)
                ra2 -= Lz * ti.floor(ra2 / Lz + 0.5)
                if Wt > 0.0:
                    lo = wrad[a] - wpos[a, 2]
                    hi = wpos[a, 2] + wrad[a] - Wt
                    for side in range(2):
                        dl = lo if side == 0 else -hi
                        if (side == 0 and lo > 0.0) or (side == 1 and hi > 0.0):
                            rel = ti.abs(dl) / wrad[a]
                            if rel > worst_i:
                                worst_i = rel
                            f2 += dl
                            t0 += (wpos[a, 1] - C[i, 1]) * dl
                            t1 -= (wpos[a, 0] - C[i, 0]) * dl
                            cnt += 1
                for kg in range(gi[0]):
                    gnc = gi[1]
                    gncz = gi[2]
                    gcs = gp[2]
                    gcsz = gp[3]
                    goff = 0
                    rfar = gp[8]
                    if kg == 1:
                        gnc = gi[4]
                        gncz = gi[5]
                        gcs = gp[4]
                        gcsz = gp[5]
                        goff = gi[3]
                        rfar = gp[6]
                    cx = int(x / gcs) % gnc
                    cy = int(y / gcs) % gnc
                    cz = int(z / gcsz) % gncz
                    reach = wrad[a] + rfar
                    kx = int(ti.ceil(reach / gcs - 1e-9))
                    kz = int(ti.ceil(reach / gcsz - 1e-9))
                    x0 = cx - kx
                    nx_ = 2 * kx + 1
                    if 2 * kx + 1 >= gnc:
                        x0 = 0
                        nx_ = gnc
                    z0 = cz - kz
                    nz_ = 2 * kz + 1
                    if 2 * kz + 1 >= gncz:
                        z0 = 0
                        nz_ = gncz
                    y0 = cy - kx
                    if 2 * kx + 1 >= gnc:
                        y0 = 0
                    for jx in range(nx_):
                        for jy in range(nx_):
                            for jz in range(nz_):
                                c = goff + (((x0 + jx) % gnc) * gnc + (y0 + jy) % gnc) * gncz + (z0 + jz) % gncz
                                for e in range(cstart[c], cstart[c] + ccount[c]):
                                    b = corder[e]
                                    ib = wown[b]
                                    if ib != i and not (same_ok[pi] == 1 and pi == ph[ib]):
                                        dx = wpos[b, 0] - wpos[a, 0]
                                        dy = wpos[b, 1] - wpos[a, 1]
                                        dz = wpos[b, 2] - wpos[a, 2]
                                        dx -= L * ti.floor(dx / L + 0.5)
                                        dy -= L * ti.floor(dy / L + 0.5)
                                        dz -= Lz * ti.floor(dz / Lz + 0.5)
                                        d2 = dx * dx + dy * dy + dz * dz
                                        need = wrad[a] + wrad[b]
                                        if d2 < need * need:
                                            d = ti.sqrt(d2)
                                            if d < 1e-12:
                                                dx = 1e-6 if a < b else -1e-6
                                                dy = 0.0
                                                dz = 0.0
                                                d = 1e-6
                                            dl = need - d
                                            rel = dl / ti.min(wrad[a], wrad[b])
                                            if rel > worst_i:
                                                worst_i = rel
                                            ex = C[ib, 0] - C[i, 0]
                                            ey = C[ib, 1] - C[i, 1]
                                            ez = C[ib, 2] - C[i, 2]
                                            ex -= L * ti.floor(ex / L + 0.5)
                                            ey -= L * ti.floor(ey / L + 0.5)
                                            ez -= Lz * ti.floor(ez / Lz + 0.5)
                                            ed = ti.sqrt(ex * ex + ey * ey + ez * ez)
                                            if ed < 1e-12:
                                                ex = 1.0 if i < ib else -1.0
                                                ey = 0.0
                                                ez = 0.0
                                                ed = 1.0
                                            fx = -0.5 * dl * ((1.0 - centre_push) * dx / d + centre_push * ex / ed)
                                            fy = -0.5 * dl * ((1.0 - centre_push) * dy / d + centre_push * ey / ed)
                                            fz = -0.5 * dl * ((1.0 - centre_push) * dz / d + centre_push * ez / ed)
                                            f0 += fx
                                            f1 += fy
                                            f2 += fz
                                            t0 += ra1 * fz - ra2 * fy
                                            t1 += ra2 * fx - ra0 * fz
                                            t2 += ra0 * fy - ra1 * fx
                                            cnt += 1
            F[i, 0] = f0
            F[i, 1] = f1
            F[i, 2] = f2
            T[i, 0] = t0
            T[i, 1] = t1
            T[i, 2] = t2
            ncon[i] = cnt
            wmax[i] = worst_i
            ti.atomic_max(worst[0], worst_i)

        @ti.func
        def move_one(i, C: ti.template(), Rm: ti.template(), F: ti.template(), T: ti.template(), ncon: ti.template(),
                     max_move: ti.template(), rotmode: ti.template(), rgv: ti.template(), rcap: ti.template(), L, Lz,
                     Wt):
            """The rigid-body move and turn of particle i (generate._relax_step)."""
            if ncon[i] > 0:
                w = 1.0 / ti.sqrt(ti.cast(ncon[i], f64))
                mx = F[i, 0] * w
                my = F[i, 1] * w
                mz = F[i, 2] * w
                mv = ti.sqrt(mx * mx + my * my + mz * mz)
                if mv > max_move[i]:
                    f = max_move[i] / mv
                    mx *= f
                    my *= f
                    mz *= f
                C[i, 0] = (C[i, 0] + mx) % L
                C[i, 1] = (C[i, 1] + my) % L
                if Wt > 0.0:
                    C[i, 2] = C[i, 2] + mz
                else:
                    C[i, 2] = (C[i, 2] + mz) % Lz
                if rotmode[i] >= 0:
                    rg = rgv[i]
                    ax = T[i, 0] * w / (rg * rg)
                    ay = T[i, 1] * w / (rg * rg)
                    az = T[i, 2] * w / (rg * rg)
                    if rotmode[i] == 1 or rotmode[i] == 2:
                        zx = Rm[i, 2, 0]
                        zy = Rm[i, 2, 1]
                        zz = Rm[i, 2, 2]
                        sp = ax * zx + ay * zy + az * zz
                        nx_ = sp * zx
                        ny_ = sp * zy
                        nz_ = sp * zz
                        if rotmode[i] == 2:
                            nz_ += az
                        ax = nx_
                        ay = ny_
                        az = nz_
                    ang = ti.sqrt(ax * ax + ay * ay + az * az)
                    if ang >= 1e-12:
                        if ang > rcap[i]:
                            f = rcap[i] / ang
                            ax *= f
                            ay *= f
                            az *= f
                            ang = rcap[i]
                        ux = ax / ang
                        uy = ay / ang
                        uz = az / ang
                        ca = ti.cos(ang)
                        sa = ti.sin(ang)
                        oc = 1.0 - ca
                        q00 = ca + ux * ux * oc
                        q01 = ux * uy * oc - uz * sa
                        q02 = ux * uz * oc + uy * sa
                        q10 = uy * ux * oc + uz * sa
                        q11 = ca + uy * uy * oc
                        q12 = uy * uz * oc - ux * sa
                        q20 = uz * ux * oc - uy * sa
                        q21 = uz * uy * oc + ux * sa
                        q22 = ca + uz * uz * oc
                        for r in range(3):
                            a0 = Rm[i, r, 0]
                            a1 = Rm[i, r, 1]
                            a2 = Rm[i, r, 2]
                            Rm[i, r, 0] = q00 * a0 + q01 * a1 + q02 * a2
                            Rm[i, r, 1] = q10 * a0 + q11 * a1 + q12 * a2
                            Rm[i, r, 2] = q20 * a0 + q21 * a1 + q22 * a2
                        nz0 = ti.sqrt(Rm[i, 2, 0] ** 2 + Rm[i, 2, 1] ** 2 + Rm[i, 2, 2] ** 2)
                        for c in range(3):
                            Rm[i, 2, c] /= nz0
                        dp = Rm[i, 0, 0] * Rm[i, 2, 0] + Rm[i, 0, 1] * Rm[i, 2, 1] + Rm[i, 0, 2] * Rm[i, 2, 2]
                        for c in range(3):
                            Rm[i, 0, c] -= dp * Rm[i, 2, c]
                        nx0 = ti.sqrt(Rm[i, 0, 0] ** 2 + Rm[i, 0, 1] ** 2 + Rm[i, 0, 2] ** 2)
                        for c in range(3):
                            Rm[i, 0, c] /= nx0
                        Rm[i, 1, 0] = Rm[i, 2, 1] * Rm[i, 0, 2] - Rm[i, 2, 2] * Rm[i, 0, 1]
                        Rm[i, 1, 1] = Rm[i, 2, 2] * Rm[i, 0, 0] - Rm[i, 2, 0] * Rm[i, 0, 2]
                        Rm[i, 1, 2] = Rm[i, 2, 0] * Rm[i, 0, 1] - Rm[i, 2, 1] * Rm[i, 0, 0]


        @ti.kernel
        def step() -> f64:
            """One step of _relax_step: every stage a top-level loop of this launch, run in order. gp: L, Lz, cs,
            csz, cs1, csz1, rmax, split, r_s, g, centre_push, Wt; gi: ng, nc, ncz, off1, nc1, ncz1, ncell, n, m."""
            L = gp[0]
            Lz = gp[1]
            g = gp[9]
            centre_push = gp[10]
            Wt = gp[11]
            ncell = gi[6]
            n = gi[7]
            m = gi[8]
            nch = (ncell + CHUNK - 1) // CHUNK
            worst[0] = 0.0
            for i in range(n):
                t = tpl[i]
                a = soff[i]
                for kk in range(tcnt[t]):
                    k = toff[t] + kk
                    qx = tq[k, 0] * g * s[i]
                    qy = tq[k, 1] * g * s[i]
                    qz = tq[k, 2] * g * s[i]
                    wpos[a, 0] = C[i, 0] + Rm[i, 0, 0] * qx + Rm[i, 1, 0] * qy + Rm[i, 2, 0] * qz
                    wpos[a, 1] = C[i, 1] + Rm[i, 0, 1] * qx + Rm[i, 1, 1] * qy + Rm[i, 2, 1] * qz
                    wpos[a, 2] = C[i, 2] + Rm[i, 0, 2] * qx + Rm[i, 1, 2] * qy + Rm[i, 2, 2] * qz
                    wrad[a] = tr[k] * g * s[i] + 0.5 * gap[i]
                    wown[a] = i
                    a += 1
            for c in range(ncell):
                ccount[c] = 0
                cfill[c] = 0
            for a in range(m):
                x = wpos[a, 0] % L
                y = wpos[a, 1] % L
                z = wpos[a, 2] % Lz
                c = 0
                if gi[0] == 2 and wrad[a] * gp[7] >= gp[6]:
                    c = gi[3] + (int(x / gp[4]) % gi[4] * gi[4] + int(y / gp[4]) % gi[4]) * gi[5] + \
                        int(z / gp[5]) % gi[5]
                else:
                    c = (int(x / gp[2]) % gi[1] * gi[1] + int(y / gp[2]) % gi[1]) * gi[2] + int(z / gp[3]) % gi[2]
                cellof[a] = c
                ti.atomic_add(ccount[c], 1)
            for cc_ in range(nch):
                lo = cc_ * CHUNK
                hi = ti.min(ncell, lo + CHUNK)
                acc = 0
                for k in range(lo, hi):
                    acc += ccount[k]
                part[cc_] = acc
            ti.loop_config(serialize=True)
            for cc_ in range(1):
                acc = 0
                for q in range(nch):
                    v = part[q]
                    part[q] = acc
                    acc += v
            for cc_ in range(nch):
                lo = cc_ * CHUNK
                hi = ti.min(ncell, lo + CHUNK)
                acc = part[cc_]
                for k in range(lo, hi):
                    cstart[k] = acc
                    acc += ccount[k]
            for a in range(m):
                c = cellof[a]
                k = ti.atomic_add(cfill[c], 1)
                corder[cstart[c] + k] = a
            for c in range(ncell):
                lo = cstart[c]
                for p in range(1, ccount[c]):
                    v = corder[lo + p]
                    q = p - 1
                    while q >= 0:
                        if corder[lo + q] >= v:
                            break
                        corder[lo + q + 1] = corder[lo + q]
                        q -= 1
                    corder[lo + q + 1] = v
            for i in range(n):
                push_one(i, C, ph, same_ok, soff, wpos, wrad, wown, cstart, ccount, corder, gp, gi, centre_push, Wt,
                         F, T, ncon, wmax, worst)
            for i in range(n):
                move_one(i, C, Rm, F, T, ncon, max_move, rotmode, rgv, rcap, L, Lz, Wt)
            return worst[0]

        self.step = step
        self.prog = _prog()

    def fits(self, nc, mc, cc, tc, nt, np_):
        return all(a >= b for a, b in zip(self.caps, (nc, mc, cc, tc, nt, np_)))

    def destroy(self):
        try:
            self.tree.destroy()
        except Exception:                                      # noqa: BLE001
            pass


def _relax_fields(n, m, ncell, ntsub, ntpl, nph):
    """The field set for these sizes: the kept one when it holds them, else a larger one (compiled once a size)."""
    need = (_cap(n, 4096), _cap(m, 4096), _cap(ncell, 4096), _cap(ntsub, 64), _cap(ntpl, 16), _cap(nph, 16))
    cur = _RF.get("obj")
    if cur is not None and cur.prog == _prog() and cur.fits(*need):
        return cur
    if cur is not None and cur.prog == _prog():
        cur.destroy()
        need = tuple(max(a, b) for a, b in zip(need, cur.caps))
    _RF["obj"] = _RelaxFields(*need)
    return _RF["obj"]


def grid_params(wrad, L, Lz, split, cap):
    """The cell grids of a step, as _relax_step sets them (wrad: the sub-sphere radii at this size). Returns the
    float and integer parameters of the kernels."""
    m = len(wrad)
    rmax = float(wrad.max())
    rsum = float(wrad.sum())
    if split > 0.0:
        small = wrad * split < rmax
        n_s = int(small.sum())
        s_sum = float(wrad[small].sum()) if n_s else 0.0
        r_s = float(wrad[small].max()) if n_s else 0.0
    else:
        n_s, s_sum, r_s = 0, 0.0, 0.0
    ng = 2 if (0 < n_s < m) else 1
    if ng == 2:
        rc0 = max(s_sum / n_s, 0.25 * r_s)
        rc1 = max((rsum - s_sum) / (m - n_s), 0.25 * rmax)
    else:
        r_s = rmax
        rc0 = max(rsum / m, 0.25 * rmax)
        rc1 = rc0
    if rc0 <= 0.0:
        rc0 = 0.25 * L
        rc1 = rc0
    nc = max(int(L / (2.0 * rc0)), 3)
    ncz = max(int(Lz / (2.0 * rc0)), 3)
    nc1 = max(int(L / (2.0 * rc1)), 3) if ng == 2 else 0
    ncz1 = max(int(Lz / (2.0 * rc1)), 3) if ng == 2 else 0
    while nc * nc * ncz + nc1 * nc1 * ncz1 > cap and (nc > 3 or ncz > 3 or nc1 > 3 or ncz1 > 3):
        if nc * nc * ncz >= nc1 * nc1 * ncz1 and (nc > 3 or ncz > 3):
            nc = max(3, (nc * 7) // 8)
            ncz = max(3, (ncz * 7) // 8)
        else:
            nc1 = max(3, (nc1 * 7) // 8)
            ncz1 = max(3, (ncz1 * 7) // 8)
    cs = L / nc
    csz = Lz / ncz
    off1 = nc * nc * ncz
    cs1 = L / nc1 if ng == 2 else cs
    csz1 = Lz / ncz1 if ng == 2 else csz
    ncell = off1 + nc1 * nc1 * ncz1
    gp = np.array([L, Lz, cs, csz, cs1, csz1, rmax, split, r_s], float)
    gi = np.array([ng, nc, ncz, off1, nc1, ncz1, ncell], np.int32)
    return gp, gi


class RelaxEngine:
    """The clump relaxation of one clump_pack call on the Taichi backend. Templates and phase rules are loaded once;
    every round (a size of the growth, up to 300 steps) loads the particles in the order clump_pack keeps them and
    the cell grids of its size; a step is then one launch."""

    def __init__(self, toff, tcnt, tq, tr, same_ok, centre_push, cap):
        self.toff_np = np.asarray(toff, np.int64)
        self.tcnt_np = np.asarray(tcnt, np.int64)
        self.tq_np = np.asarray(tq, float).reshape(-1, 3)
        self.tr_np = np.asarray(tr, float)
        self.same_ok_np = np.asarray(same_ok, np.int64)
        self.centre_push = float(centre_push)
        self.cap = int(cap)
        self.R = None
        self.n = 0
        self.steps = 0
        self.seconds = 0.0

    def round(self, C, Rm, s, tpl, gap, ph, rotmode, max_move, rgv, rcap, g, L, Lz, Wt, split):
        """The particles of a round, the size g and the step limits; the cell grids of this size."""
        n = len(s)
        tpl = np.asarray(tpl, np.int64)
        cnt = self.tcnt_np[tpl]
        soff = np.zeros(n + 1, np.int64)
        soff[1:] = np.cumsum(cnt)
        m = int(soff[-1])
        k_sub = (np.concatenate([np.arange(self.toff_np[t], self.toff_np[t] + self.tcnt_np[t]) for t in tpl])
                 if n else np.zeros(0, np.int64))
        wrad = self.tr_np[k_sub] * float(g) * np.repeat(np.asarray(s, float), cnt) + \
            0.5 * np.repeat(np.asarray(gap, float), cnt)
        gpa, gia = grid_params(wrad, float(L), float(Lz), float(split), self.cap)
        ncell = int(gia[6])
        R = _relax_fields(n, m, ncell, len(self.tr_np), len(self.tcnt_np), len(self.same_ok_np))
        if R is not self.R:
            self.R = R
            f = R.f
            _put(f["tq"], self.tq_np, len(self.tq_np))
            _put(f["tr"], self.tr_np, len(self.tr_np))
            _put(f["toff"], self.toff_np, len(self.toff_np))
            _put(f["tcnt"], self.tcnt_np, len(self.tcnt_np))
            _put(f["same_ok"], self.same_ok_np, len(self.same_ok_np))
        f = R.f
        _put(f["C"], C, n)
        _put(f["Rm"], Rm, n)
        _put(f["s"], s, n)
        _put(f["gap"], gap, n)
        _put(f["max_move"], max_move, n)
        _put(f["rgv"], rgv, n)
        _put(f["rcap"], rcap, n)
        _put(f["tpl"], tpl, n)
        _put(f["ph"], ph, n)
        _put(f["rotmode"], rotmode, n)
        _put(f["soff"], soff, n + 1)
        gp16 = np.zeros(16)
        gp16[:9] = gpa
        gp16[9:12] = [float(g), self.centre_push, float(Wt)]
        gi16 = np.zeros(16, np.int64)
        gi16[:7] = gia
        gi16[7:9] = [n, m]
        _put(f["gp"], gp16, 16)
        _put(f["gi"], gi16, 16)
        self.n = n

    def step(self):
        """One relaxation step (one launch); returns the largest overlap relative to the smaller sub-sphere radius."""
        t0 = time.time()
        w = float(self.R.step())
        self.steps += 1
        self.seconds += time.time() - t0
        return w

    def read(self):
        """The centres and rotations after the steps of the round."""
        f = self.R.f
        return (np.ascontiguousarray(f["C"].to_numpy()[:self.n]), np.ascontiguousarray(f["Rm"].to_numpy()[:self.n]))


def _check_case(GEN, kind, rng):
    """A random state of one kind and its one-step comparison: (largest centre difference / size, rotation
    difference, worst difference). 'mix': spheres and turning three-sphere clumps, the clumps of one phase allowed to
    overlap; 'film': walls at z = 0 and Wt, clumps keeping their axis (modes 1 and 2); 'bimodal': spheres of sizes
    10:1, two cell grids."""
    n, L = 600, 10.0
    templates = [(np.zeros((1, 3)), np.array([0.5])),
                 (np.array([[0.0, 0.0, -0.3], [0.0, 0.0, 0.0], [0.0, 0.0, 0.3]]), np.array([0.25, 0.3, 0.25]))]
    toff = np.array([0, 1], np.int64)
    tcnt = np.array([1, 3], np.int64)
    tq = np.concatenate([q for q, _ in templates])
    tr = np.concatenate([r for _, r in templates])
    Lz, Wt, split = L, 0.0, 0.0
    if kind == "bimodal":
        tpl = np.zeros(n, np.int64)
        s = np.where(rng.random(n) < 0.02, 4.0, 0.4) * (0.9 + 0.2 * rng.random(n))
        rotmode = np.full(n, -1, np.int64)
        split = GEN.RELAX_GRID_SPLIT
        g = 0.9
    else:
        tpl = (rng.random(n) < 0.4).astype(np.int64)
        s = 0.9 + 0.3 * rng.random(n)
        g = 0.8
        if kind == "film":
            rotmode = np.where(tpl == 1, rng.integers(1, 3, n), -1).astype(np.int64)
            Wt, Lz = 6.0, 6.0 + 3.0
        else:
            rotmode = np.where(tpl == 1, 0, -1).astype(np.int64)
    C = rng.random((n, 3)) * np.array([L, L, Wt if Wt > 0 else Lz])
    Rm = np.array([np.linalg.qr(rng.standard_normal((3, 3)))[0] for _ in range(n)])
    gap = np.full(n, 0.02 if kind == "film" else 0.0)
    ph = tpl.copy()
    same_ok = np.array([0, 1], np.int64)
    circ = np.where(tpl == 1, 0.55, 0.5)
    size = g * s * circ
    max_move = 0.125 * size
    rgv = 0.5 * g * s * circ
    rcap = np.minimum(0.08, max_move / np.maximum(g * s * circ, 1e-300))
    m = int(tcnt[tpl].sum())
    cap = 100_000
    eng = RelaxEngine(toff, tcnt, tq, tr, same_ok, GEN.CENTRE_PUSH, cap)
    eng.round(C.copy(), Rm.copy(), s, tpl, gap, ph, rotmode, max_move, rgv, rcap, g, L, Lz, Wt, split)
    w1 = eng.step()
    Cg, Rg = eng.read()
    C2, R2 = np.ascontiguousarray(C.copy()), np.ascontiguousarray(Rm.copy())
    wpos, wrad, wown = np.zeros((m, 3)), np.zeros(m), np.zeros(m, np.int64)
    head, nxt = np.empty(cap + 64, np.int64), np.empty(m, np.int64)
    F, T, ncon = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n, np.int64)
    soff, wmax = np.empty(n + 1, np.int64), np.empty(n)
    w2 = GEN._relax_step(C2, R2, s, tpl, toff, tcnt, tq, tr, gap, ph, same_ok, rotmode, L, g, wpos, wrad, wown,
                         head, nxt, F, T, ncon, max_move, soff, wmax, rgv, rcap, Lz, Wt, split)
    dC = C2 - Cg
    dC[:, :2] -= L * np.round(dC[:, :2] / L)
    if Wt <= 0.0:
        dC[:, 2] -= Lz * np.round(dC[:, 2] / Lz)
    return (float(np.max(np.abs(dC)) / float(np.min(size))), float(np.max(np.abs(R2 - Rg))),
            abs(w1 - w2) / max(abs(w2), 1e-300))


def _check_jam(GEN, kind, rng):
    """Twenty FIRE steps of 1,500 spheres from random positions (a box, or a film between walls), the GPU kernels
    against the Numba minimisation: the largest difference of a centre over the smallest radius. FIRE is smooth,
    so the two stay together over these steps."""
    n, L = 1500, 24.0
    r = 0.5 + 0.2 * rng.random(n)
    Lz, Wt = (L, 0.0) if kind == "box" else (L + 6.0, 16.0)
    x = rng.random((n, 3)) * np.array([L, L, Wt if Wt else Lz])
    if Wt:
        x[:, 2] = np.minimum(r, 0.5 * Wt) + rng.random(n) * np.maximum(Wt - 2 * r, 0)
    x1, x2 = x.copy(), np.ascontiguousarray(x.copy())
    JamEngine(L, Lz, Wt).minimise(x1, r, 20, GEN.JAM_FIRE_UTOL, GEN.JAM_FIRE_SKIN)
    GEN._jam_minimise(x2, r, L, Lz, Wt, max_steps=20)
    d = x1 - x2
    d[:, :2] -= L * np.round(d[:, :2] / L)
    if not Wt:
        d[:, 2] -= Lz * np.round(d[:, 2] / Lz)
    return float(np.max(np.abs(d)) / float(np.min(r)))


def _check_poly(GEN):
    """Twenty FIRE steps of irregular polyhedra (a small dense packing caught at its first minimisation), the GPU
    kernels against the Numba minimisation: the largest difference of a centre over the mean bounding radius, and of
    the turns."""
    caught = {}
    orig = GEN._poly_minimise

    def spy(x, Q, geo, g, rotmode, cone_on, L, Lz, Wt, z0, cosmax, **kw):
        caught["args"] = (x.copy(), Q.copy(), geo, g, rotmode.copy(), cone_on.copy(), L, Lz, Wt, z0.copy(), cosmax)
        raise KeyboardInterrupt
    ph = [dict(name="g", shape="polyhedron", size_um={"d": 3.0, "poly": "irregular", "n_vertices": 12, "variants": 2},
               dist={"type": "mono"}, vf=0.55, orientation={"mode": "iso"}, overlap=False, gap_frac=0.0)]
    GEN._poly_minimise = spy
    mode = os.environ.get("MPSIM_GEN_GPU")
    os.environ["MPSIM_GEN_GPU"] = "off"
    try:
        GEN.generate(40, 0.3, ph, seed=4, log=lambda *a: None, contacts="keep")
    except KeyboardInterrupt:
        pass
    finally:
        GEN._poly_minimise = orig
        if mode is None:
            os.environ.pop("MPSIM_GEN_GPU", None)
        else:
            os.environ["MPSIM_GEN_GPU"] = mode
    x, Q, geo, g, rotmode, cone_on, L, Lz, Wt, z0, cosmax = caught["args"]
    x1, Q1 = x.copy(), Q.copy()
    PolyJamEngine().minimise(x1, Q1, geo, g, rotmode, cone_on, float(L), float(Lz), float(Wt), z0, cosmax, 20,
                             GEN.JAM_FIRE_UTOL, GEN.JAM_FIRE_SKIN)
    x2, Q2 = np.ascontiguousarray(x.copy()), np.ascontiguousarray(Q.copy())
    os.environ["MPSIM_GEN_GPU"] = "off"
    try:
        orig(x2, Q2, geo, g, rotmode, cone_on, L, Lz, Wt, z0, cosmax, max_steps=20)
    finally:
        if mode is None:
            os.environ.pop("MPSIM_GEN_GPU", None)
        else:
            os.environ["MPSIM_GEN_GPU"] = mode
    d = x1 - x2
    d[:, :2] -= L * np.round(d[:, :2] / L)
    d[:, 2] -= Lz * np.round(d[:, 2] / Lz)
    _POLY_CAUGHT["args"] = caught["args"]
    return max(float(np.max(np.abs(d)) / float(np.mean(geo["Rb"]))), float(np.max(np.abs(Q1 - Q2))))


_POLY_CAUGHT = {}


def _check_poly_mc(GEN):
    """Three Monte-Carlo sweeps on the board of the polyhedra _check_poly caught, at 0.9 of their size (overlapping,
    so moves are taken and refused), of every particle and of a third of them: the kernels against the CPU's board
    moves (generate._poly_mc_run with the GPU off), from the same random numbers."""
    if "args" not in _POLY_CAUGHT:
        _check_poly(GEN)
    x, Q, geo, g, rotmode, cone_on, L, Lz, Wt, z0, cosmax = _POLY_CAUGHT["args"]
    g = 0.9
    n = len(x)
    bd = GEN.poly_board(float(L), float(Lz), float(Wt), 2.0 * float(np.max(geo["Rb"])) * g)
    if bd is None:
        raise RuntimeError("the check's box holds no board")
    worst = 0.0
    for pick in (np.arange(n, dtype=np.int64), np.arange(0, n, 3, dtype=np.int64)):
        x1, Q1 = x.copy(), Q.copy()
        t1 = PolyJamEngine().mc_sweeps(x1, Q1, geo, g, rotmode, cone_on, float(L), float(Lz), float(Wt), z0, cosmax, 3,
                                       np.random.default_rng(11), pick, bd[0], bd[1], GEN.JAM_FIRE_SKIN)
        x2, Q2 = np.ascontiguousarray(x.copy()), np.ascontiguousarray(Q.copy())
        mode = os.environ.get("MPSIM_GEN_GPU")
        os.environ["MPSIM_GEN_GPU"] = "off"
        try:
            t2 = GEN._poly_mc_run(x2, Q2, geo, g, rotmode, cone_on, L, Lz, Wt, z0, cosmax, 3, np.random.default_rng(11),
                                  pick=pick)
        finally:
            if mode is None:
                os.environ.pop("MPSIM_GEN_GPU", None)
            else:
                os.environ["MPSIM_GEN_GPU"] = mode
        if not 0 < t2 < 3 * len(pick):
            raise RuntimeError(f"the check's moves were taken {t2} of {3 * len(pick)} times")
        d = x1 - x2
        d[:, :2] -= L * np.round(d[:, :2] / L)
        d[:, 2] -= Lz * np.round(d[:, 2] / Lz)
        worst = max(worst, float(np.max(np.abs(d)) / float(np.mean(geo["Rb"]))), float(np.max(np.abs(Q1 - Q2))),
                    float(t1 != t2))
    return worst


def _check_ell(GEN):
    """Twenty FIRE steps of platelets (spheroids c/a 0.4, kept within their cone), the GPU kernels against Numba."""
    caught = {}
    orig = GEN._ell_minimise

    def spy(x, Q, semi, rotmode, L, Lz, Wt, z0, cosmax, **kw):
        caught["a"] = (x.copy(), Q.copy(), semi.copy(), rotmode.copy(), L, Lz, Wt, z0.copy(), cosmax)
        raise KeyboardInterrupt
    ph = [dict(name="p", shape="spheroid", size_um={"d": 3.0, "aspect": 0.4}, dist={"type": "mono"}, vf=0.5,
               orientation={"mode": "iso"}, overlap=False, gap_frac=0.0)]
    GEN._ell_minimise = spy
    mode = os.environ.get("MPSIM_GEN_GPU")
    os.environ["MPSIM_GEN_GPU"] = "off"
    try:
        GEN.generate(40, 0.3, ph, seed=4, log=lambda *a: None, contacts="keep")
    except KeyboardInterrupt:
        pass
    finally:
        GEN._ell_minimise = orig
    try:
        x, Q, semi, rotmode, L, Lz, Wt, z0, cosmax = caught["a"]
        x2, Q2 = np.ascontiguousarray(x.copy()), np.ascontiguousarray(Q.copy())
        orig(x2, Q2, semi, rotmode, L, Lz, Wt, z0, cosmax, max_steps=20)
    finally:
        if mode is None:
            os.environ.pop("MPSIM_GEN_GPU", None)
        else:
            os.environ["MPSIM_GEN_GPU"] = mode
    x1, Q1 = x.copy(), Q.copy()
    EllJamEngine().minimise(x1, Q1, semi, rotmode, float(L), float(Lz), float(Wt), z0, cosmax, 20, GEN.JAM_FIRE_UTOL,
                            GEN.JAM_FIRE_SKIN)
    d = x1 - x2
    d[:, :2] -= L * np.round(d[:, :2] / L)
    d[:, 2] -= Lz * np.round(d[:, 2] / Lz)
    return max(float(np.max(np.abs(d)) / float(semi.min())), float(np.max(np.abs(Q1 - Q2))))


def _check_cyl(GEN, rng):
    """Twenty FIRE steps of 1,200 cylinders along z (radius 0.3-0.5, half length 0.8-1.6) from random positions in a
    film, the GPU kernels against the Numba minimisation."""
    n, L = 1200, 20.0
    rad = 0.3 + 0.2 * rng.random(n)
    hl = 0.8 + 0.8 * rng.random(n)
    Wt, Lz = 12.0, 12.0 + 4.0
    x = rng.random((n, 3)) * np.array([L, L, Wt])
    x[:, 2] = np.minimum(hl, 0.5 * Wt) + rng.random(n) * np.maximum(Wt - 2 * hl, 0)
    x1, x2 = x.copy(), np.ascontiguousarray(x.copy())
    CylJamEngine().minimise(x1, rad, hl, L, Lz, Wt, hl, 20, GEN.JAM_FIRE_UTOL, GEN.JAM_FIRE_SKIN)
    mode = os.environ.get("MPSIM_GEN_GPU")
    os.environ["MPSIM_GEN_GPU"] = "off"
    try:
        GEN._cyl_minimise(x2, rad, hl, L, Lz, Wt, hl, max_steps=20)
    finally:
        if mode is None:
            os.environ.pop("MPSIM_GEN_GPU", None)
        else:
            os.environ["MPSIM_GEN_GPU"] = mode
    d = x1 - x2
    d[:, :2] -= L * np.round(d[:, :2] / L)
    return float(np.max(np.abs(d)) / float(np.min(rad)))


def self_check(log=None):
    """Before the first use on a GPU: one relaxation step from random states of spheres and turning clumps, of a
    film between walls and of a 10:1 blend on two cell grids, the GPU kernels against the Numba step. True when
    every particle's move and turn agree within CHECK_TOL; kept for the process. (Over several steps the two part
    at rounding: a pair pushed apart lands at contact exactly, and whether it still counts as a contact - which
    sets the particle's next move - goes by the last bit.)"""
    if _STATE["checked"] is not None:
        return _STATE["checked"]
    from . import generate as GEN
    t0 = time.time()
    rng = np.random.default_rng(7)
    ok, why = True, ""
    try:
        if _arch() is None:
            raise RuntimeError("no Taichi backend for the generator")
        errs = {k: _check_case(GEN, k, rng) for k in ("mix", "film", "bimodal")}
        errs.update({"FIRE " + k: (_check_jam(GEN, k, rng),) for k in ("box", "film")})
        errs["polyhedra"] = (_check_poly(GEN),)
        errs["ellipsoids"] = (_check_ell(GEN),)
        errs["cylinders"] = (_check_cyl(GEN, rng),)
        errs.update({"MC " + k: (_check_mc(GEN, k, rng),) for k in ("box", "film")})
        errs["MC polyhedra"] = (_check_poly_mc(GEN),)
        worst = max(max(e) for e in errs.values())
        ok = bool(worst < CHECK_TOL)
        why = "one relaxation step, 20 FIRE steps (spheres, polyhedra, ellipsoids, cylinders) and 3 Monte-Carlo sweeps from random states, largest difference " + ", ".join(
            f"{k} {max(e):.1e}" for k, e in errs.items())
    except Exception as e:                                     # noqa: BLE001
        ok, why = False, f"the kernels failed: {type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"
    _STATE["checked"] = ok
    _STATE["why"] = why
    if log is not None:
        log(f"    structure generation on the GPU: self-check {'passed' if ok else 'FAILED - the CPU from here'} "
            f"({why}; {time.time() - t0:.1f} s)")
    return ok


def release(log=None):
    """Gives back the GPU memory the structure generation took, once the structure is built (5.16.0): the fields kept
    for the next packing and the Taichi program itself, whose CUDA memory pool (a gigabyte at least) stayed on the card
    for the rest of the run. The solves that followed - the AMReX GPU worker, another process - had that much less, and
    where they did not fit Windows put the rest in shared system memory, where they crawled: irregular polyhedra (on
    the GPU from 600 particles) solved their thermal conductivity slower than on the CPU, while sphere packings below
    the spheres' GPU thresholds never started Taichi. A packing after this starts it again (its kernels from the disk
    cache). Returns whether anything was given back."""
    from .solvers import suspension as SU
    if SU._TI.get("arch") != "cuda":
        return False
    for cache in (_RF, _JF, _PF, _EF, _CF, _MF):
        obj = cache.pop("obj", None)
        if obj is not None:
            obj.destroy()
    try:
        import taichi as ti
        ti.reset()
    except Exception:                                          # noqa: BLE001
        pass
    SU._TI["arch"] = None
    _STATE["said"] = None
    _STATE["said_mc"] = None
    if log is not None:
        log("    the GPU memory of the structure generation given back for the solves")
    return True


def engine_for(toff, tcnt, tq, tr, same_ok, centre_push, cap, m, log=None):
    """A RelaxEngine when this relaxation goes to the GPU (or to the Taichi CPU kernels, asked for), else None."""
    mode = _mode()
    if mode == "off" or (mode == "auto" and m < GPU_MIN_SUB):
        return None
    arch = _arch(log)
    if arch is None:
        return None
    if arch == "cuda" and not self_check(log):
        return None
    try:
        eng = RelaxEngine(toff, tcnt, tq, tr, same_ok, centre_push, cap)
        eng.arch = arch
    except Exception as e:                                     # noqa: BLE001
        if log is not None:
            log(f"    (the GPU relaxation did not start: {e}; the CPU instead)")
        return None
    said = f"clump relaxation on {'the NVIDIA GPU (CUDA)' if arch == 'cuda' else 'the CPU (Taichi kernels)'}"
    if log is not None and _STATE.get("said") != said:
        log("    " + said)
        _STATE["said"] = said
    return eng





# =========================================================================
# the jamming of spheres by energy minimisation (generate.jam_spheres, FIRE)
# =========================================================================
# generate._jam_minimise relaxes the overlap energy U = sum (r_i + r_j - d)^2 / 2 of spheres from random positions by
# FIRE steps (Bitzek et al. 2006), the neighbour lists rebuilt whenever a sphere has moved half the skin. Large
# packings (20,000 spheres and more near their loading, or any packing at 97 % of its random close packing) are made
# this way. The kernels below are the same: the cells and lists of _jam_cells / _jam_neighbours (the members of a cell
# in descending number, so every sphere's list has the order of the Numba one), the forces of _jam_forces, and one
# FIRE step of _jam_fire per launch, its sums over the spheres taken in fixed chunks in a fixed order.
JAM_GPU_MIN = 4000         # spheres, at least, for the GPU


class _JamFields:
    """Fields and kernels of the jamming for up to nc spheres, cc cells and lc neighbour entries."""

    def __init__(self, nc, cc, lc):
        import taichi as ti
        f64, i32 = ti.f64, ti.i32
        self.caps = (nc, cc, lc)
        fb = ti.FieldsBuilder()

        def fld(dt, shape):
            f = ti.field(dt)
            fb.dense(ti.ij if isinstance(shape, tuple) else ti.i, shape).place(f)
            return f
        x = fld(f64, (nc, 3))
        v = fld(f64, (nc, 3))
        F = fld(f64, (nc, 3))
        xref = fld(f64, (nc, 3))
        r = fld(f64, nc)
        Ui = fld(f64, nc)
        cellof = fld(i32, nc)
        corder = fld(i32, nc)
        nbc = fld(i32, nc)
        start = fld(i32, nc + 1)
        lst = fld(i32, lc)
        ccount = fld(i32, cc)
        cfill = fld(i32, cc)
        cstart = fld(i32, cc)
        part_i = fld(i32, max(cc, nc) // CHUNK + 2)
        part_f = fld(f64, 3 * (nc // CHUNK + 2))
        sc = fld(f64, 4)
        st = fld(f64, 8)
        gp = fld(f64, 16)
        gi = fld(i32, 16)
        self.tree = fb.finalize()
        self.f = dict(x=x, v=v, r=r, st=st, gp=gp, gi=gi)

        @ti.func
        def scan_into(cnt: ti.template(), out: ti.template(), nitem, part: ti.template()):
            """out[k] = sum of cnt before k (out[nitem] the total), in fixed chunks."""
            nch = (nitem + CHUNK - 1) // CHUNK
            for cc_ in range(nch):
                lo = cc_ * CHUNK
                hi = ti.min(nitem, lo + CHUNK)
                acc = 0
                for k in range(lo, hi):
                    acc += cnt[k]
                part[cc_] = acc
            ti.loop_config(serialize=True)
            for cc_ in range(1):
                acc = 0
                for q in range(nch):
                    w = part[q]
                    part[q] = acc
                    acc += w
                out[nitem] = acc
            for cc_ in range(nch):
                lo = cc_ * CHUNK
                hi = ti.min(nitem, lo + CHUNK)
                acc = part[cc_]
                for k in range(lo, hi):
                    out[k] = acc
                    acc += cnt[k]

        @ti.func
        def search(i, write):
            """The neighbours of sphere i in the cells' order: counted, or written from start[i]."""
            L = gp[0]
            Lz = gp[1]
            cs = gp[3]
            csz = gp[4]
            skin = gp[5]
            rmax = gp[6]
            nc_ = gi[0]
            ncz = gi[1]
            k = 0
            cx = int((x[i, 0] % L) / cs) % nc_
            cy = int((x[i, 1] % L) / cs) % nc_
            cz = int((x[i, 2] % Lz) / csz) % ncz
            reach = r[i] + rmax + skin
            kx = int(ti.ceil(reach / cs - 1e-9))
            kz = int(ti.ceil(reach / csz - 1e-9))
            x0 = cx - kx
            nx_ = 2 * kx + 1
            if 2 * kx + 1 >= nc_:
                x0 = 0
                nx_ = nc_
            z0 = cz - kz
            nz_ = 2 * kz + 1
            if 2 * kz + 1 >= ncz:
                z0 = 0
                nz_ = ncz
            y0 = cy - kx
            if 2 * kx + 1 >= nc_:
                y0 = 0
            for jx in range(nx_):
                for jy in range(nx_):
                    for jz in range(nz_):
                        c = (((x0 + jx) % nc_) * nc_ + (y0 + jy) % nc_) * ncz + (z0 + jz) % ncz
                        for e in range(cstart[c], cstart[c] + ccount[c]):
                            j = corder[e]
                            if j != i:
                                dx = x[i, 0] - x[j, 0]
                                dy = x[i, 1] - x[j, 1]
                                dz = x[i, 2] - x[j, 2]
                                dx -= L * ti.floor(dx / L + 0.5)
                                dy -= L * ti.floor(dy / L + 0.5)
                                dz -= Lz * ti.floor(dz / Lz + 0.5)
                                sr = r[i] + r[j] + skin
                                if dx * dx + dy * dy + dz * dz < sr * sr:
                                    if write == 1:
                                        lst[start[i] + k] = j
                                    k += 1
            return k

        @ti.kernel
        def build() -> i32:
            """Wraps the centres, sorts them into cells and counts every sphere's neighbours; returns the entries
            the lists need (gp: L, Lz, Wt, cs, csz, skin, rmax; gi: nc, ncz, n)."""
            L = gp[0]
            Lz = gp[1]
            nc_ = gi[0]
            ncz = gi[1]
            n = gi[2]
            ncell = nc_ * nc_ * ncz
            for i in range(n):
                x[i, 0] = x[i, 0] % L
                x[i, 1] = x[i, 1] % L
                if gp[2] <= 0.0:
                    x[i, 2] = x[i, 2] % Lz
            for c in range(ncell):
                ccount[c] = 0
                cfill[c] = 0
            for i in range(n):
                cx = int((x[i, 0] % L) / gp[3]) % nc_
                cy = int((x[i, 1] % L) / gp[3]) % nc_
                cz = int((x[i, 2] % Lz) / gp[4]) % ncz
                c = (cx * nc_ + cy) * ncz + cz
                cellof[i] = c
                ti.atomic_add(ccount[c], 1)
            scan_into(ccount, cstart, ncell, part_i)
            for i in range(n):
                c = cellof[i]
                k = ti.atomic_add(cfill[c], 1)
                corder[cstart[c] + k] = i
            for c in range(ncell):
                lo = cstart[c]
                for p in range(1, ccount[c]):
                    w = corder[lo + p]
                    q = p - 1
                    while q >= 0:
                        if corder[lo + q] >= w:
                            break
                        corder[lo + q + 1] = corder[lo + q]
                        q -= 1
                    corder[lo + q + 1] = w
            for i in range(n):
                nbc[i] = search(i, 0)
            scan_into(nbc, start, n, part_i)
            return start[n]

        @ti.func
        def force_one(i, L, Lz, Wt):
            fx = 0.0
            fy = 0.0
            fz = 0.0
            u = 0.0
            for q in range(start[i], start[i + 1]):
                j = lst[q]
                dx = x[i, 0] - x[j, 0]
                dy = x[i, 1] - x[j, 1]
                dz = x[i, 2] - x[j, 2]
                dx -= L * ti.floor(dx / L + 0.5)
                dy -= L * ti.floor(dy / L + 0.5)
                dz -= Lz * ti.floor(dz / Lz + 0.5)
                s_ = r[i] + r[j]
                d2 = dx * dx + dy * dy + dz * dz
                if d2 < s_ * s_:
                    d = ti.sqrt(d2)
                    if d < 1e-9 * s_:
                        dx = 1e-6 * s_ if i < j else -1e-6 * s_
                        dy = 0.0
                        dz = 0.0
                        d = 1e-6 * s_
                    ov = s_ - d
                    u += 0.25 * ov * ov
                    f = ov / d
                    fx += f * dx
                    fy += f * dy
                    fz += f * dz
            if Wt > 0.0:
                lo = r[i] - x[i, 2]
                if lo > 0.0:
                    u += 0.5 * lo * lo
                    fz += lo
                hi = x[i, 2] + r[i] - Wt
                if hi > 0.0:
                    u += 0.5 * hi * hi
                    fz -= hi
            F[i, 0] = fx
            F[i, 1] = fy
            F[i, 2] = fz
            Ui[i] = u

        @ti.func
        def energy(n):
            nch = (n + CHUNK - 1) // CHUNK
            for cc_ in range(nch):
                s_ = 0.0
                for i in range(cc_ * CHUNK, ti.min(n, cc_ * CHUNK + CHUNK)):
                    s_ += Ui[i]
                part_f[cc_] = s_
            ti.loop_config(serialize=True)
            for cc_ in range(1):
                U = 0.0
                for q in range(nch):
                    U += part_f[q]
                sc[2] = U

        @ti.kernel
        def lists_and_forces() -> f64:
            """Writes the lists, keeps the positions they were made at, and the forces; returns the energy."""
            n = gi[2]
            for i in range(n):
                search(i, 1)
            for i in range(n):
                for k in ti.static(range(3)):
                    xref[i, k] = x[i, k]
            for i in range(n):
                force_one(i, gp[0], gp[1], gp[2])
            energy(n)
            return sc[2]

        @ti.kernel
        def fire_step() -> ti.types.vector(3, f64):
            """One step of _jam_fire: the FIRE mixing, the move and the new forces. st = [dt, alpha, steps since the
            last uphill step, mixing on, scale, alpha used]; returns (energy, largest squared force, largest squared
            move since the lists)."""
            n = gi[2]
            nch = (n + CHUNK - 1) // CHUNK
            L = gp[0]
            Lz = gp[1]
            Wt = gp[2]
            sc[0] = 0.0
            sc[1] = 0.0
            for cc_ in range(nch):
                P = 0.0
                vn = 0.0
                fn = 0.0
                for i in range(cc_ * CHUNK, ti.min(n, cc_ * CHUNK + CHUNK)):
                    for k in ti.static(range(3)):
                        P += F[i, k] * v[i, k]
                        vn += v[i, k] * v[i, k]
                        fn += F[i, k] * F[i, k]
                part_f[3 * cc_] = P
                part_f[3 * cc_ + 1] = vn
                part_f[3 * cc_ + 2] = fn
            ti.loop_config(serialize=True)
            for cc_ in range(1):
                P = 0.0
                vn = 0.0
                fn = 0.0
                for q in range(nch):
                    P += part_f[3 * q]
                    vn += part_f[3 * q + 1]
                    fn += part_f[3 * q + 2]
                dt = st[0]
                a = st[1]
                since = st[2]
                if P > 0.0:
                    st[3] = 1.0
                    st[4] = ti.sqrt(vn) / ti.max(ti.sqrt(fn), 1e-300)
                    st[5] = a
                    if since > 5:
                        dt = ti.min(dt * 1.1, 0.25)
                        a *= 0.99
                    since += 1
                else:
                    st[3] = 0.0
                    dt *= 0.5
                    a = 0.1
                    since = 0
                st[0] = dt
                st[1] = a
                st[2] = since
            for i in range(n):
                dt = st[0]
                for k in ti.static(range(3)):
                    if st[3] > 0.5:
                        v[i, k] = (1.0 - st[5]) * v[i, k] + st[5] * F[i, k] * st[4]
                    else:
                        v[i, k] = 0.0
                    v[i, k] += F[i, k] * dt
                    x[i, k] += v[i, k] * dt
                ex = x[i, 0] - xref[i, 0]
                ey = x[i, 1] - xref[i, 1]
                ez = x[i, 2] - xref[i, 2]
                ti.atomic_max(sc[0], ex * ex + ey * ey + ez * ez)
            for i in range(n):
                force_one(i, L, Lz, Wt)
                ti.atomic_max(sc[1], F[i, 0] ** 2 + F[i, 1] ** 2 + F[i, 2] ** 2)
            energy(n)
            return ti.Vector([sc[2], sc[1], sc[0]])

        @ti.kernel
        def zero_v():
            for i in range(gi[2]):
                for k in ti.static(range(3)):
                    v[i, k] = 0.0
                    F[i, k] = 0.0

        self.build = build
        self.lists_and_forces = lists_and_forces
        self.fire_step = fire_step
        self.zero_v = zero_v
        self.prog = _prog()

    def fits(self, nc, cc, lc):
        return all(a >= b for a, b in zip(self.caps, (nc, cc, lc)))

    def destroy(self):
        try:
            self.tree.destroy()
        except Exception:                                      # noqa: BLE001
            pass


def _jam_fields(n, ncell, nlist):
    need = (_cap(n, 4096), _cap(ncell, 4096), _cap(nlist, 65536))
    cur = _JF.get("obj")
    if cur is not None and cur.prog == _prog() and cur.fits(*need):
        return cur
    if cur is not None and cur.prog == _prog():
        cur.destroy()
        need = tuple(max(a, b) for a, b in zip(need, cur.caps))
    _JF["obj"] = _JamFields(*need)
    return _JF["obj"]


class JamEngine:
    """generate._jam_minimise on the Taichi backend: spheres in the box, relaxed in place."""

    def __init__(self, L, Lz, Wt):
        self.L, self.Lz, self.Wt = float(L), float(Lz), float(Wt)
        self.steps = 0
        self.seconds = 0.0

    def minimise(self, x, r, max_steps, utol_rel, skin_rel, should_stop=None, progress=None):
        """Minimises the overlap energy of the spheres x (n, 3; updated in place) of radii r. Returns (cleared,
        steps) as _jam_minimise."""
        t0 = time.time()
        n = len(r)
        r = np.ascontiguousarray(r, np.float64)
        rm = float(np.mean(r))
        rmax = float(np.max(r))
        skin = skin_rel * rm
        rc = max(rm, 0.25 * rmax)
        L, Lz, Wt = self.L, self.Lz, self.Wt
        nc = max(int(L / (2.0 * rc)), 3)
        ncz = max(int(Lz / (2.0 * rc)), 3)
        while nc * nc * ncz > 60_000_000 and (nc > 3 or ncz > 3):
            nc, ncz = max(3, (nc * 7) // 8), max(3, (ncz * 7) // 8)
        ncell = nc * nc * ncz
        gp16 = np.zeros(16)
        gp16[:7] = [L, Lz, Wt, L / nc, Lz / ncz, skin, rmax]
        gi16 = np.zeros(16, np.int64)
        gi16[:3] = [nc, ncz, n]
        Jf = _jam_fields(n, ncell, 32 * n)
        utol = utol_rel * rm * rm
        ftol = 1e-11 * rm
        half_skin = 0.5 * skin
        steps = 0
        out = (False, 0)
        xs = np.ascontiguousarray(x, np.float64)

        def load(J, xs_, fire_state):
            f = J.f
            _put(f["x"], xs_, n)
            _put(f["r"], r, n)
            _put(f["gp"], gp16, 16)
            _put(f["gi"], gi16, 16)
            J.zero_v()
            _put(f["st"], fire_state, 8)
        load(Jf, xs, np.array([0.05, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
        try:
            while True:
                if should_stop is not None and should_stop():
                    raise InterruptedError
                need = int(Jf.build())
                if need > Jf.caps[2]:
                    # more neighbour entries than the lists hold: larger fields, the state carried over
                    xs_now = Jf.f["x"].to_numpy()[:n]
                    v_now = Jf.f["v"].to_numpy()[:n]
                    st_now = Jf.f["st"].to_numpy()
                    Jf = _jam_fields(n, ncell, need)
                    load(Jf, xs_now, st_now)
                    _put(Jf.f["v"], v_now, n)
                    Jf.build()
                U = float(Jf.lists_and_forces())
                if U / n < utol:
                    out = (True, steps)
                    break
                if progress is not None:
                    progress(steps, U / n / (rm * rm))
                code = 2
                while steps < max_steps:
                    res = Jf.fire_step()
                    steps += 1
                    U, f2, d2 = float(res[0]), float(res[1]), float(res[2])
                    if U / n < utol:
                        code = 0
                        break
                    if math.sqrt(f2) < ftol:
                        code = 1
                        break
                    if math.sqrt(d2) > half_skin:
                        code = 3
                        break
                    if (steps & 255) == 0 and should_stop is not None and should_stop():
                        raise InterruptedError
                if code != 3 or steps >= max_steps:
                    out = (code == 0, steps)
                    break
        finally:
            x[:] = Jf.f["x"].to_numpy()[:n]
            self.steps += steps
            self.seconds += time.time() - t0
        return out


def jam_engine_for(n, L, Lz, Wt, r, log=None):
    """A JamEngine when this jamming goes to the GPU (or to the Taichi CPU kernels, asked for), else None."""
    mode = _mode()
    if mode == "off" or (mode == "auto" and n < JAM_GPU_MIN):
        return None
    arch = _arch(log)
    if arch is None:
        return None
    if arch == "cuda" and not self_check(log):
        return None
    eng = JamEngine(L, Lz, Wt)
    eng.arch = arch
    return eng


# =========================================================================
# the exact packing of convex polyhedra (generate._poly_minimise: separating axes, FIRE on positions and turns)
# =========================================================================
# The same steps as _poly_world / _poly_sat / _poly_forces / _poly_fire and the orientation rules (_ell_rotate,
# _ell_cone, _ell_cone_push, _ell_torque_rule): every particle sums the pushes and torques of its own pairs, the
# neighbour lists are made as for the spheres (bounding spheres, the cells in descending order), and FIRE's sums
# over the particles are taken in fixed chunks. The separating-axis test ends where an axis separates the pair
# (a flag in place of the Numba function's early return).
POLY_GPU_MIN = 600         # polyhedra, at least, for the GPU (each pair costs a separating-axis test)
_PF = {}


class _PolyFields:
    def __init__(self, nc, cc, lc, VM, FM, EM, bc=4096):
        import taichi as ti
        f64, i32, u64 = ti.f64, ti.i32, ti.u64
        self.caps = (nc, cc, lc, VM, FM, EM, bc)
        fb = ti.FieldsBuilder()

        def fld(dt, shape):
            f = ti.field(dt)
            nd = len(shape) if isinstance(shape, tuple) else 1
            fb.dense([ti.i, ti.ij, ti.ijk][nd - 1], shape).place(f)
            return f
        x = fld(f64, (nc, 3))
        v = fld(f64, (nc, 3))
        w = fld(f64, (nc, 3))
        F = fld(f64, (nc, 3))
        T = fld(f64, (nc, 3))
        xref = fld(f64, (nc, 3))
        Q = fld(f64, (nc, 3, 3))
        z0 = fld(f64, (nc, 3))
        rb = fld(f64, nc)           # bounding radius x g
        Rb = fld(f64, nc)           # bounding radius (the pair test uses g (Rb_i + Rb_j))
        rgg = fld(f64, nc)          # radius of gyration x g
        Ui = fld(f64, nc)
        rotm = fld(i32, nc)
        cone = fld(i32, nc)
        lv = fld(f64, (nc, VM, 3))
        ln = fld(f64, (nc, FM, 3))
        le = fld(f64, (nc, EM, 3))
        ef = fld(i32, (nc, EM, 2))
        nv = fld(i32, nc)
        nf = fld(i32, nc)
        ne = fld(i32, nc)
        wv = fld(f64, (nc, VM, 3))
        wn = fld(f64, (nc, FM, 3))
        we = fld(f64, (nc, EM, 3))
        cellof = fld(i32, nc)
        corder = fld(i32, nc)
        nbc = fld(i32, nc)
        start = fld(i32, nc + 1)
        lst = fld(i32, lc)
        ccount = fld(i32, cc)
        cfill = fld(i32, cc)
        cstart = fld(i32, cc)
        part_i = fld(i32, max(cc, nc) // CHUNK + 2)
        part_f = fld(f64, 3 * (nc // CHUNK + 2))
        sc = fld(f64, 4)
        st = fld(f64, 8)
        gp = fld(f64, 16)           # L, Lz, Wt, cs, csz, skin, rmax, g, cosmax
        gi = fld(i32, 16)           # nc, ncz, n
        # the Monte-Carlo moves on the board (generate._poly_mc_colour): the pick, its cells, the moves taken
        pk = fld(i32, nc)
        bid = fld(i32, nc)
        border = fld(i32, nc)
        bcount = fld(i32, bc)
        bstart = fld(i32, bc + 1)
        bfill = fld(i32, bc)
        part_b = fld(i32, max(bc, nc) // CHUNK + 2)
        mcp = fld(f64, 16)          # step_t, step_r, half skin, shift x y z, cell sides x y z
        mci = fld(i32, 8)           # cells along x y z, particles picked, cells
        macc = fld(ti.i64, 2)
        self.tree = fb.finalize()
        self.f = dict(x=x, v=v, w=w, Q=Q, z0=z0, rb=rb, Rb=Rb, rgg=rgg, rotm=rotm, cone=cone, lv=lv, ln=ln, le=le,
                      ef=ef, nv=nv, nf=nf, ne=ne, st=st, gp=gp, gi=gi, Ui=Ui, pk=pk, mcp=mcp, mci=mci)

        @ti.func
        def scan_into(cnt: ti.template(), out: ti.template(), nitem, part: ti.template()):
            nch = (nitem + CHUNK - 1) // CHUNK
            for cc_ in range(nch):
                lo = cc_ * CHUNK
                hi = ti.min(nitem, lo + CHUNK)
                acc = 0
                for k in range(lo, hi):
                    acc += cnt[k]
                part[cc_] = acc
            ti.loop_config(serialize=True)
            for cc_ in range(1):
                acc = 0
                for q in range(nch):
                    w_ = part[q]
                    part[q] = acc
                    acc += w_
                out[nitem] = acc
            for cc_ in range(nch):
                lo = cc_ * CHUNK
                hi = ti.min(nitem, lo + CHUNK)
                acc = part[cc_]
                for k in range(lo, hi):
                    out[k] = acc
                    acc += cnt[k]

        @ti.func
        def search(i, write):
            L = gp[0]
            Lz = gp[1]
            cs = gp[3]
            csz = gp[4]
            skin = gp[5]
            rmax = gp[6]
            nc_ = gi[0]
            ncz = gi[1]
            k = 0
            cx = int((x[i, 0] % L) / cs) % nc_
            cy = int((x[i, 1] % L) / cs) % nc_
            cz = int((x[i, 2] % Lz) / csz) % ncz
            reach = rb[i] + rmax + skin
            kx = int(ti.ceil(reach / cs - 1e-9))
            kz = int(ti.ceil(reach / csz - 1e-9))
            x0 = cx - kx
            nx_ = 2 * kx + 1
            if 2 * kx + 1 >= nc_:
                x0 = 0
                nx_ = nc_
            z0_ = cz - kz
            nz_ = 2 * kz + 1
            if 2 * kz + 1 >= ncz:
                z0_ = 0
                nz_ = ncz
            y0 = cy - kx
            if 2 * kx + 1 >= nc_:
                y0 = 0
            for jx in range(nx_):
                for jy in range(nx_):
                    for jz in range(nz_):
                        c = (((x0 + jx) % nc_) * nc_ + (y0 + jy) % nc_) * ncz + (z0_ + jz) % ncz
                        for e in range(cstart[c], cstart[c] + ccount[c]):
                            j = corder[e]
                            if j != i:
                                dx = x[i, 0] - x[j, 0]
                                dy = x[i, 1] - x[j, 1]
                                dz = x[i, 2] - x[j, 2]
                                dx -= L * ti.floor(dx / L + 0.5)
                                dy -= L * ti.floor(dy / L + 0.5)
                                dz -= Lz * ti.floor(dz / Lz + 0.5)
                                sr = rb[i] + rb[j] + skin
                                if dx * dx + dy * dy + dz * dz < sr * sr:
                                    if write == 1:
                                        lst[start[i] + k] = j
                                    k += 1
            return k

        @ti.func
        def world_one(i, g):
            for k in range(nv[i]):
                for c in ti.static(range(3)):
                    wv[i, k, c] = g * (lv[i, k, 0] * Q[i, 0, c] + lv[i, k, 1] * Q[i, 1, c] + lv[i, k, 2] * Q[i, 2, c])
            for k in range(nf[i]):
                for c in ti.static(range(3)):
                    wn[i, k, c] = ln[i, k, 0] * Q[i, 0, c] + ln[i, k, 1] * Q[i, 1, c] + ln[i, k, 2] * Q[i, 2, c]
            for k in range(ne[i]):
                for c in ti.static(range(3)):
                    we[i, k, c] = le[i, k, 0] * Q[i, 0, c] + le[i, k, 1] * Q[i, 1, c] + le[i, k, 2] * Q[i, 2, c]

        @ti.func
        def proj(i, ax, ay, az):
            lo = 1e300
            hi = -1e300
            klo = 0
            khi = 0
            for k in range(nv[i]):
                p = wv[i, k, 0] * ax + wv[i, k, 1] * ay + wv[i, k, 2] * az
                if p < lo:
                    lo = p
                    klo = k
                if p > hi:
                    hi = p
                    khi = k
            return ti.Vector([lo, hi, ti.cast(klo, f64), ti.cast(khi, f64)])

        @ti.func
        def sat(i, j, rx, ry, rz):
            """_poly_sat: (depth, axis x, y, z, kind) - depth 0 where an axis separates them."""
            best = 1e300
            bx = 0.0
            by = 0.0
            bz = 0.0
            bkind = 0
            sep = 0
            for side in range(2):
                a = i
                if side == 1:
                    a = j
                for f in range(nf[a]):
                    if sep == 0:
                        ax = wn[a, f, 0]
                        ay = wn[a, f, 1]
                        az = wn[a, f, 2]
                        pi_ = proj(i, ax, ay, az)
                        pj = proj(j, ax, ay, az)
                        rn = rx * ax + ry * ay + rz * az
                        o1 = pi_[1] - (rn + pj[0])
                        o2 = (rn + pj[1]) - pi_[0]
                        if o1 <= 0.0 or o2 <= 0.0:
                            sep = 1
                        else:
                            if o1 < best:
                                best = o1
                                bx = ax
                                by = ay
                                bz = az
                                bkind = side
                            if o2 < best:
                                best = o2
                                bx = -ax
                                by = -ay
                                bz = -az
                                bkind = side
            for p in range(ne[i]):
                if sep == 0:
                    a0 = wn[i, ef[i, p, 0], 0]
                    a1 = wn[i, ef[i, p, 0], 1]
                    a2 = wn[i, ef[i, p, 0], 2]
                    b0 = wn[i, ef[i, p, 1], 0]
                    b1 = wn[i, ef[i, p, 1], 1]
                    b2 = wn[i, ef[i, p, 1], 2]
                    bxa0 = b1 * a2 - b2 * a1
                    bxa1 = b2 * a0 - b0 * a2
                    bxa2 = b0 * a1 - b1 * a0
                    for q in range(ne[j]):
                        if sep == 0:
                            c0 = -wn[j, ef[j, q, 0], 0]
                            c1 = -wn[j, ef[j, q, 0], 1]
                            c2 = -wn[j, ef[j, q, 0], 2]
                            d0 = -wn[j, ef[j, q, 1], 0]
                            d1 = -wn[j, ef[j, q, 1], 1]
                            d2 = -wn[j, ef[j, q, 1], 2]
                            cba = c0 * bxa0 + c1 * bxa1 + c2 * bxa2
                            dba = d0 * bxa0 + d1 * bxa1 + d2 * bxa2
                            if cba * dba < 0.0:
                                dxc0 = d1 * c2 - d2 * c1
                                dxc1 = d2 * c0 - d0 * c2
                                dxc2 = d0 * c1 - d1 * c0
                                adc = a0 * dxc0 + a1 * dxc1 + a2 * dxc2
                                bdc = b0 * dxc0 + b1 * dxc1 + b2 * dxc2
                                if not (adc * bdc >= 0.0 or cba * bdc <= 0.0):
                                    ax = we[i, p, 1] * we[j, q, 2] - we[i, p, 2] * we[j, q, 1]
                                    ay = we[i, p, 2] * we[j, q, 0] - we[i, p, 0] * we[j, q, 2]
                                    az = we[i, p, 0] * we[j, q, 1] - we[i, p, 1] * we[j, q, 0]
                                    nn = ti.sqrt(ax * ax + ay * ay + az * az)
                                    if nn >= 1e-6:
                                        ax /= nn
                                        ay /= nn
                                        az /= nn
                                        pi_ = proj(i, ax, ay, az)
                                        pj = proj(j, ax, ay, az)
                                        rn = rx * ax + ry * ay + rz * az
                                        o1 = pi_[1] - (rn + pj[0])
                                        o2 = (rn + pj[1]) - pi_[0]
                                        if o1 <= 0.0 or o2 <= 0.0:
                                            sep = 1
                                        else:
                                            if o1 < best:
                                                best = o1
                                                bx = ax
                                                by = ay
                                                bz = az
                                                bkind = 2
                                            if o2 < best:
                                                best = o2
                                                bx = -ax
                                                by = -ay
                                                bz = -az
                                                bkind = 2
            out = ti.Vector([best, bx, by, bz, ti.cast(bkind, f64)])
            if sep == 1:
                out = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0])
            return out

        @ti.func
        def rotate(i, ax, ay, az):
            ang = ti.sqrt(ax * ax + ay * ay + az * az)
            if ang >= 1e-15:
                ux = ax / ang
                uy = ay / ang
                uz = az / ang
                ca = ti.cos(ang)
                sa = ti.sin(ang)
                oc = 1.0 - ca
                q00 = ca + ux * ux * oc
                q01 = ux * uy * oc - uz * sa
                q02 = ux * uz * oc + uy * sa
                q10 = uy * ux * oc + uz * sa
                q11 = ca + uy * uy * oc
                q12 = uy * uz * oc - ux * sa
                q20 = uz * ux * oc - uy * sa
                q21 = uz * uy * oc + ux * sa
                q22 = ca + uz * uz * oc
                for r in ti.static(range(3)):
                    a0 = Q[i, r, 0]
                    a1 = Q[i, r, 1]
                    a2 = Q[i, r, 2]
                    Q[i, r, 0] = q00 * a0 + q01 * a1 + q02 * a2
                    Q[i, r, 1] = q10 * a0 + q11 * a1 + q12 * a2
                    Q[i, r, 2] = q20 * a0 + q21 * a1 + q22 * a2
                nz0 = ti.sqrt(Q[i, 2, 0] ** 2 + Q[i, 2, 1] ** 2 + Q[i, 2, 2] ** 2)
                for c in ti.static(range(3)):
                    Q[i, 2, c] /= nz0
                dp = Q[i, 0, 0] * Q[i, 2, 0] + Q[i, 0, 1] * Q[i, 2, 1] + Q[i, 0, 2] * Q[i, 2, 2]
                for c in ti.static(range(3)):
                    Q[i, 0, c] -= dp * Q[i, 2, c]
                nx0 = ti.sqrt(Q[i, 0, 0] ** 2 + Q[i, 0, 1] ** 2 + Q[i, 0, 2] ** 2)
                for c in ti.static(range(3)):
                    Q[i, 0, c] /= nx0
                Q[i, 1, 0] = Q[i, 2, 1] * Q[i, 0, 2] - Q[i, 2, 2] * Q[i, 0, 1]
                Q[i, 1, 1] = Q[i, 2, 2] * Q[i, 0, 0] - Q[i, 2, 0] * Q[i, 0, 2]
                Q[i, 1, 2] = Q[i, 2, 0] * Q[i, 0, 1] - Q[i, 2, 1] * Q[i, 0, 0]

        @ti.func
        def cone_back(i, cosmax):
            zx = Q[i, 2, 0]
            zy = Q[i, 2, 1]
            zz = Q[i, 2, 2]
            c = zx * z0[i, 0] + zy * z0[i, 1] + zz * z0[i, 2]
            if c < cosmax:
                ax = zy * z0[i, 2] - zz * z0[i, 1]
                ay = zz * z0[i, 0] - zx * z0[i, 2]
                az = zx * z0[i, 1] - zy * z0[i, 0]
                sn = ti.sqrt(ax * ax + ay * ay + az * az)
                if sn >= 1e-15:
                    ang = ti.atan2(sn, c) - ti.acos(cosmax)
                    rotate(i, ax / sn * ang, ay / sn * ang, az / sn * ang)

        @ti.func
        def rules(i, cosmax):
            """_ell_torque_rule, then _ell_cone_push for a particle kept in its cone."""
            m = rotm[i]
            if m < 0:
                T[i, 0] = 0.0
                T[i, 1] = 0.0
                T[i, 2] = 0.0
            elif m == 1 or m == 2:
                zx = Q[i, 2, 0]
                zy = Q[i, 2, 1]
                zz = Q[i, 2, 2]
                sp = T[i, 0] * zx + T[i, 1] * zy + T[i, 2] * zz
                tz = T[i, 2]
                T[i, 0] = sp * zx
                T[i, 1] = sp * zy
                T[i, 2] = sp * zz
                if m == 2:
                    T[i, 2] += tz - sp * zz * zz
            if cone[i] == 1 and cosmax > -1.0:
                zx = Q[i, 2, 0]
                zy = Q[i, 2, 1]
                zz = Q[i, 2, 2]
                c = zx * z0[i, 0] + zy * z0[i, 1] + zz * z0[i, 2]
                if c <= cosmax + 1e-9:
                    kx = z0[i, 1] * zz - z0[i, 2] * zy
                    ky = z0[i, 2] * zx - z0[i, 0] * zz
                    kz = z0[i, 0] * zy - z0[i, 1] * zx
                    kn = ti.sqrt(kx * kx + ky * ky + kz * kz)
                    if kn >= 1e-15:
                        kx /= kn
                        ky /= kn
                        kz /= kn
                        tk = T[i, 0] * kx + T[i, 1] * ky + T[i, 2] * kz
                        if tk > 0.0:
                            T[i, 0] -= tk * kx
                            T[i, 1] -= tk * ky
                            T[i, 2] -= tk * kz
                        wk = w[i, 0] * kx + w[i, 1] * ky + w[i, 2] * kz
                        if wk > 0.0:
                            w[i, 0] -= wk * kx
                            w[i, 1] -= wk * ky
                            w[i, 2] -= wk * kz

        @ti.func
        def force_one(i, g, L, Lz, Wt):
            fx = 0.0
            fy = 0.0
            fz = 0.0
            tx = 0.0
            ty = 0.0
            tz = 0.0
            u = 0.0
            for q in range(start[i], start[i + 1]):
                j = lst[q]
                rx = x[j, 0] - x[i, 0]
                ry = x[j, 1] - x[i, 1]
                rz = x[j, 2] - x[i, 2]
                rx -= L * ti.floor(rx / L + 0.5)
                ry -= L * ti.floor(ry / L + 0.5)
                rz -= Lz * ti.floor(rz / Lz + 0.5)
                sb = g * (Rb[i] + Rb[j])
                if rx * rx + ry * ry + rz * rz < sb * sb:
                    s_ = sat(i, j, rx, ry, rz)
                    d = s_[0]
                    if d > 0.0:
                        ax = s_[1]
                        ay = s_[2]
                        az = s_[3]
                        kind = int(s_[4])
                        if kind == 1:
                            jmin = 1e300
                            for k in range(nv[j]):
                                pk = (rx + wv[j, k, 0]) * ax + (ry + wv[j, k, 1]) * ay + (rz + wv[j, k, 2]) * az
                                if pk < jmin:
                                    jmin = pk
                            for k in range(nv[i]):
                                sk = wv[i, k, 0] * ax + wv[i, k, 1] * ay + wv[i, k, 2] * az - jmin
                                if sk > 0.0:
                                    u += 0.25 * sk * sk
                                    gx = -sk * ax
                                    gy = -sk * ay
                                    gz = -sk * az
                                    px = wv[i, k, 0]
                                    py = wv[i, k, 1]
                                    pz = wv[i, k, 2]
                                    fx += gx
                                    fy += gy
                                    fz += gz
                                    tx += py * gz - pz * gy
                                    ty += pz * gx - px * gz
                                    tz += px * gy - py * gx
                        else:
                            imax = -1e300
                            for k in range(nv[i]):
                                pk = wv[i, k, 0] * ax + wv[i, k, 1] * ay + wv[i, k, 2] * az
                                if pk > imax:
                                    imax = pk
                            for k in range(nv[j]):
                                px = rx + wv[j, k, 0]
                                py = ry + wv[j, k, 1]
                                pz = rz + wv[j, k, 2]
                                sk = imax - (px * ax + py * ay + pz * az)
                                if sk > 0.0:
                                    u += 0.25 * sk * sk
                                    gx = -sk * ax
                                    gy = -sk * ay
                                    gz = -sk * az
                                    fx += gx
                                    fy += gy
                                    fz += gz
                                    tx += py * gz - pz * gy
                                    ty += pz * gx - px * gz
                                    tz += px * gy - py * gx
            if Wt > 0.0:
                pr = proj(i, 0.0, 0.0, 1.0)
                klo = int(pr[2])
                khi = int(pr[3])
                ov = -(x[i, 2] + pr[0])
                if ov > 0.0:
                    u += 0.5 * ov * ov
                    fz += ov
                    tx += wv[i, klo, 1] * ov
                    ty -= wv[i, klo, 0] * ov
                ov = x[i, 2] + pr[1] - Wt
                if ov > 0.0:
                    u += 0.5 * ov * ov
                    fz -= ov
                    tx -= wv[i, khi, 1] * ov
                    ty += wv[i, khi, 0] * ov
            F[i, 0] = fx
            F[i, 1] = fy
            F[i, 2] = fz
            T[i, 0] = tx
            T[i, 1] = ty
            T[i, 2] = tz
            Ui[i] = u

        @ti.func
        def energy(n):
            nch = (n + CHUNK - 1) // CHUNK
            for cc_ in range(nch):
                s_ = 0.0
                for i in range(cc_ * CHUNK, ti.min(n, cc_ * CHUNK + CHUNK)):
                    s_ += Ui[i]
                part_f[cc_] = s_
            ti.loop_config(serialize=True)
            for cc_ in range(1):
                U = 0.0
                for q in range(nch):
                    U += part_f[q]
                sc[2] = U

        @ti.kernel
        def build() -> i32:
            L = gp[0]
            Lz = gp[1]
            nc_ = gi[0]
            ncz = gi[1]
            n = gi[2]
            ncell = nc_ * nc_ * ncz
            for i in range(n):
                x[i, 0] = x[i, 0] % L
                x[i, 1] = x[i, 1] % L
                if gp[2] <= 0.0:
                    x[i, 2] = x[i, 2] % Lz
            for c in range(ncell):
                ccount[c] = 0
                cfill[c] = 0
            for i in range(n):
                cx = int((x[i, 0] % L) / gp[3]) % nc_
                cy = int((x[i, 1] % L) / gp[3]) % nc_
                cz = int((x[i, 2] % Lz) / gp[4]) % ncz
                c = (cx * nc_ + cy) * ncz + cz
                cellof[i] = c
                ti.atomic_add(ccount[c], 1)
            scan_into(ccount, cstart, ncell, part_i)
            for i in range(n):
                c = cellof[i]
                k = ti.atomic_add(cfill[c], 1)
                corder[cstart[c] + k] = i
            for c in range(ncell):
                lo = cstart[c]
                for p in range(1, ccount[c]):
                    w_ = corder[lo + p]
                    q = p - 1
                    while q >= 0:
                        if corder[lo + q] >= w_:
                            break
                        corder[lo + q + 1] = corder[lo + q]
                        q -= 1
                    corder[lo + q + 1] = w_
            for i in range(n):
                nbc[i] = search(i, 0)
            scan_into(nbc, start, n, part_i)
            return start[n]

        @ti.kernel
        def lists_and_forces() -> f64:
            n = gi[2]
            g = gp[7]
            for i in range(n):
                search(i, 1)
            for i in range(n):
                for k in ti.static(range(3)):
                    xref[i, k] = x[i, k]
            for i in range(n):
                world_one(i, g)
            for i in range(n):
                force_one(i, g, gp[0], gp[1], gp[2])
                rules(i, gp[8])
            energy(n)
            return sc[2]

        @ti.kernel
        def fire_step() -> ti.types.vector(3, f64):
            n = gi[2]
            nch = (n + CHUNK - 1) // CHUNK
            L = gp[0]
            Lz = gp[1]
            Wt = gp[2]
            g = gp[7]
            cosmax = gp[8]
            sc[0] = 0.0
            sc[1] = 0.0
            for cc_ in range(nch):
                P = 0.0
                vn = 0.0
                fn = 0.0
                for i in range(cc_ * CHUNK, ti.min(n, cc_ * CHUNK + CHUNK)):
                    for k in ti.static(range(3)):
                        P += F[i, k] * v[i, k] + T[i, k] / rgg[i] * w[i, k]
                        vn += v[i, k] * v[i, k] + w[i, k] * w[i, k]
                        fn += F[i, k] * F[i, k] + (T[i, k] / rgg[i]) ** 2
                part_f[3 * cc_] = P
                part_f[3 * cc_ + 1] = vn
                part_f[3 * cc_ + 2] = fn
            ti.loop_config(serialize=True)
            for cc_ in range(1):
                P = 0.0
                vn = 0.0
                fn = 0.0
                for q in range(nch):
                    P += part_f[3 * q]
                    vn += part_f[3 * q + 1]
                    fn += part_f[3 * q + 2]
                dt = st[0]
                a = st[1]
                since = st[2]
                if P > 0.0:
                    st[3] = 1.0
                    st[4] = ti.sqrt(vn) / ti.max(ti.sqrt(fn), 1e-300)
                    st[5] = a
                    if since > 5:
                        dt = ti.min(dt * 1.1, 0.25)
                        a *= 0.99
                    since += 1
                else:
                    st[3] = 0.0
                    dt *= 0.5
                    a = 0.1
                    since = 0
                st[0] = dt
                st[1] = a
                st[2] = since
            for i in range(n):
                dt = st[0]
                for k in ti.static(range(3)):
                    if st[3] > 0.5:
                        v[i, k] = (1.0 - st[5]) * v[i, k] + st[5] * F[i, k] * st[4]
                        w[i, k] = (1.0 - st[5]) * w[i, k] + st[5] * T[i, k] / rgg[i] * st[4]
                    else:
                        v[i, k] = 0.0
                        w[i, k] = 0.0
                    v[i, k] += F[i, k] * dt
                    w[i, k] += T[i, k] / rgg[i] * dt
                    x[i, k] += v[i, k] * dt
                rotate(i, w[i, 0] * dt / rgg[i], w[i, 1] * dt / rgg[i], w[i, 2] * dt / rgg[i])
                if cone[i] == 1 and cosmax > -1.0:
                    cone_back(i, cosmax)
                ex = x[i, 0] - xref[i, 0]
                ey = x[i, 1] - xref[i, 1]
                ez = x[i, 2] - xref[i, 2]
                ti.atomic_max(sc[0], ex * ex + ey * ey + ez * ez)
            for i in range(n):
                world_one(i, g)
            for i in range(n):
                force_one(i, g, L, Lz, Wt)
                rules(i, cosmax)
                fi = F[i, 0] ** 2 + F[i, 1] ** 2 + F[i, 2] ** 2 + (T[i, 0] ** 2 + T[i, 1] ** 2 + T[i, 2] ** 2) / rgg[i] ** 2
                ti.atomic_max(sc[1], fi)
            energy(n)
            return ti.Vector([sc[2], sc[1], sc[0]])

        @ti.kernel
        def zero_vw():
            for i in range(gi[2]):
                for k in ti.static(range(3)):
                    v[i, k] = 0.0
                    w[i, k] = 0.0
                    F[i, k] = 0.0
                    T[i, k] = 0.0

        @ti.func
        def board_of(px, py, pz):
            bx = int(((px - mcp[3]) % gp[0]) / mcp[6])
            by = int(((py - mcp[4]) % gp[0]) / mcp[7])
            bz = int(((pz - mcp[5]) % gp[1]) / mcp[8])
            if bx >= mci[0]:
                bx = mci[0] - 1
            if by >= mci[1]:
                by = mci[1] - 1
            if bz >= mci[2]:
                bz = mci[2] - 1
            return (bx * mci[1] + by) * mci[2] + bz

        @ti.func
        def overlap_sum(a, i, px, py, pz, g, bound):
            """The summed squared overlap depths of row a (particle i's shape) at p against i's neighbours, in the
            lists' order; stops once above bound."""
            L = gp[0]
            Lz = gp[1]
            e = 0.0
            for q in range(start[i], start[i + 1]):
                if e <= bound:
                    j = lst[q]
                    rx = x[j, 0] - px
                    ry = x[j, 1] - py
                    rz = x[j, 2] - pz
                    rx -= L * ti.floor(rx / L + 0.5)
                    ry -= L * ti.floor(ry / L + 0.5)
                    rz -= Lz * ti.floor(rz / Lz + 0.5)
                    sb = g * (Rb[i] + Rb[j])
                    if rx * rx + ry * ry + rz * rz < sb * sb:
                        d = sat(a, j, rx, ry, rz)[0]
                        if d > 0.0:
                            e += d * d
            return e

        @ti.func
        def trial(i, m, u, b):
            """generate._poly_trial: one move of particle i from the draws u, row m holding the trial."""
            Wt = gp[2]
            g = gp[7]
            cosmax = gp[8]
            step_t = mcp[0]
            step_r = mcp[1]
            hs = mcp[2]
            taken = 0
            e_old = overlap_sum(i, i, x[i, 0], x[i, 1], x[i, 2], g, 1e300)
            px = x[i, 0]
            py = x[i, 1]
            pz = x[i, 2]
            if u[1] < 0.5:
                k = ti.min(int(u[2] * 3.0), 2)
                dd = (2.0 * u[3] - 1.0) * step_t
                if k == 0:
                    px += dd
                elif k == 1:
                    py += dd
                else:
                    pz += dd
            else:
                px += (2.0 * u[3] - 1.0) * step_t
                py += (2.0 * u[4] - 1.0) * step_t
                pz += (2.0 * u[5] - 1.0) * step_t
            ex = px - xref[i, 0]
            ey = py - xref[i, 1]
            ez = pz - xref[i, 2]
            ok = 1
            if ex * ex + ey * ey + ez * ez > hs * hs:
                ok = 0
            if ok == 1 and board_of(px, py, pz) != b:
                ok = 0
            if ok == 1:
                for r in ti.static(range(3)):
                    for c in ti.static(range(3)):
                        Q[m, r, c] = Q[i, r, c]
                md = rotm[i]
                if md >= 0 and step_r > 0.0:
                    ang = (2.0 * u[6] - 1.0) * step_r
                    if md == 0:
                        a1 = ti.sqrt(-2.0 * ti.log(1.0 - u[8]))
                        ux = a1 * ti.cos(2.0 * math.pi * u[9])
                        uy = a1 * ti.sin(2.0 * math.pi * u[9])
                        uz = ti.sqrt(-2.0 * ti.log(1.0 - u[10])) * ti.cos(2.0 * math.pi * u[11])
                        un = ti.sqrt(ux * ux + uy * uy + uz * uz) + 1e-300
                        rotate(m, ux / un * ang, uy / un * ang, uz / un * ang)
                    elif md == 2 and u[7] < 0.5:
                        rotate(m, 0.0, 0.0, ang)
                    else:
                        rotate(m, Q[i, 2, 0] * ang, Q[i, 2, 1] * ang, Q[i, 2, 2] * ang)
                    if cone[i] == 1 and cosmax > -1.0:
                        if Q[m, 2, 0] * z0[i, 0] + Q[m, 2, 1] * z0[i, 1] + Q[m, 2, 2] * z0[i, 2] < cosmax:
                            ok = 0
            if ok == 1:
                nv[m] = nv[i]
                nf[m] = nf[i]
                ne[m] = ne[i]
                for k in range(nv[i]):
                    for c in ti.static(range(3)):
                        wv[m, k, c] = g * (lv[i, k, 0] * Q[m, 0, c] + lv[i, k, 1] * Q[m, 1, c] + lv[i, k, 2] * Q[m, 2, c])
                for k in range(nf[i]):
                    for c in ti.static(range(3)):
                        wn[m, k, c] = ln[i, k, 0] * Q[m, 0, c] + ln[i, k, 1] * Q[m, 1, c] + ln[i, k, 2] * Q[m, 2, c]
                for k in range(ne[i]):
                    ef[m, k, 0] = ef[i, k, 0]
                    ef[m, k, 1] = ef[i, k, 1]
                    for c in ti.static(range(3)):
                        we[m, k, c] = le[i, k, 0] * Q[m, 0, c] + le[i, k, 1] * Q[m, 1, c] + le[i, k, 2] * Q[m, 2, c]
                if Wt > 0.0:
                    pr = proj(m, 0.0, 0.0, 1.0)
                    if pz + pr[0] < 0.0 or pz + pr[1] > Wt:
                        ok = 0
            if ok == 1:
                if overlap_sum(m, i, px, py, pz, g, e_old * (1.0 + 1e-12)) > e_old * (1.0 + 1e-12):
                    ok = 0
            if ok == 1:
                x[i, 0] = px
                x[i, 1] = py
                x[i, 2] = pz
                for r in ti.static(range(3)):
                    for c in ti.static(range(3)):
                        Q[i, r, c] = Q[m, r, c]
                for k in range(nv[i]):
                    for c in ti.static(range(3)):
                        wv[i, k, c] = wv[m, k, c]
                for k in range(nf[i]):
                    for c in ti.static(range(3)):
                        wn[i, k, c] = wn[m, k, c]
                for k in range(ne[i]):
                    for c in ti.static(range(3)):
                        we[i, k, c] = we[m, k, c]
                taken = 1
            return taken

        @ti.kernel
        def mc_lists():
            """After build: the neighbour lists, the positions they were made at and every particle's shape."""
            n = gi[2]
            g = gp[7]
            for i in range(n):
                search(i, 1)
            for i in range(n):
                for k in ti.static(range(3)):
                    xref[i, k] = x[i, k]
            for i in range(n):
                world_one(i, g)

        @ti.kernel
        def mc_set(sx: f64, sy: f64, sz: f64, step_t: f64, step_r: f64, hs: f64):
            for q in range(1):
                mcp[0] = step_t
                mcp[1] = step_r
                mcp[2] = hs
                mcp[3] = sx
                mcp[4] = sy
                mcp[5] = sz
                macc[0] = 0
                macc[1] = 0

        @ti.kernel
        def mc_bin():
            npk = mci[3]
            nbt = mci[4]
            for c in range(nbt):
                bcount[c] = 0
                bfill[c] = 0
            for t in range(npk):
                i = pk[t]
                bb = board_of(x[i, 0], x[i, 1], x[i, 2])
                bid[t] = bb
                ti.atomic_add(bcount[bb], 1)
            scan_into(bcount, bstart, nbt, part_b)
            for t in range(npk):
                bb = bid[t]
                k = ti.atomic_add(bfill[bb], 1)
                border[bstart[bb] + k] = pk[t]
            for c in range(nbt):
                lo = bstart[c]
                for p in range(1, bcount[c]):
                    w_ = border[lo + p]
                    q = p - 1
                    while q >= 0:
                        if border[lo + q] <= w_:
                            break
                        border[lo + q + 1] = border[lo + q]
                        q -= 1
                    border[lo + q + 1] = w_

        @ti.kernel
        def mc_pass(colour: i32, seed: u64):
            n = gi[2]
            nbt = mci[4]
            nyz = mci[1] * mci[2]
            for bb in range(nbt):
                bx = bb // nyz
                by = (bb // mci[2]) % mci[1]
                bz = bb % mci[2]
                if (bx % 2) * 4 + (by % 2) * 2 + (bz % 2) == colour:
                    lo = bstart[bb]
                    cnt = bstart[bb + 1] - lo
                    stt = seed ^ (ti.cast(bb, u64) * ti.u64(0x9E3779B97F4A7C15))
                    stt = (stt ^ (stt >> ti.u64(30))) * ti.u64(0xBF58476D1CE4E5B9)
                    stt = (stt ^ (stt >> ti.u64(27))) * ti.u64(0x94D049BB133111EB)
                    stt = (stt ^ (stt >> ti.u64(31))) | ti.u64(1)
                    a_ = 0
                    for _t in range(cnt):
                        u = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                        for q in ti.static(range(12)):
                            stt ^= stt >> ti.u64(12)
                            stt ^= stt << ti.u64(25)
                            stt ^= stt >> ti.u64(27)
                            u[q] = ti.cast((stt * ti.u64(0x2545F4914F6CDD1D)) >> ti.u64(11), f64) * (1.0 / 9007199254740992.0)
                        i = border[lo + int(u[0] * cnt)]
                        a_ += trial(i, n + bb, u, bb)
                    ti.atomic_add(macc[0], a_)
                    ti.atomic_add(macc[1], cnt)

        @ti.kernel
        def mc_taken() -> ti.types.vector(2, ti.i64):
            return ti.Vector([macc[0], macc[1]])

        self.mc_lists = mc_lists
        self.mc_set = mc_set
        self.mc_bin = mc_bin
        self.mc_pass = mc_pass
        self.mc_taken = mc_taken
        self.build = build
        self.lists_and_forces = lists_and_forces
        self.fire_step = fire_step
        self.zero_vw = zero_vw
        self.prog = _prog()

    def fits(self, *need):
        return all(a >= b for a, b in zip(self.caps, need))

    def destroy(self):
        try:
            self.tree.destroy()
        except Exception:                                      # noqa: BLE001
            pass


def _poly_fields(n, ncell, nlist, VM, FM, EM, nboard=0):
    need = (_cap(n, 1024), _cap(ncell, 4096), _cap(nlist, 65536), int(VM), int(FM), int(EM), _cap(nboard, 4096))
    cur = _PF.get("obj")
    if cur is not None and cur.prog == _prog() and cur.fits(*need) and cur.caps[3:6] == need[3:6]:
        return cur
    if cur is not None and cur.prog == _prog():
        cur.destroy()
        if cur.caps[3:6] == need[3:6]:
            need = tuple(max(a, b) for a, b in zip(need, cur.caps))
    _PF["obj"] = _PolyFields(*need)
    return _PF["obj"]


class PolyJamEngine:
    """generate._poly_minimise on the Taichi backend."""

    def __init__(self):
        self.steps = 0
        self.seconds = 0.0

    def minimise(self, x, Q, geo, g, rotmode, cone_on, L, Lz, Wt, z0, cosmax, max_steps, utol_rel, skin_rel,
                 should_stop=None, progress=None, ui_out=None):
        t0 = time.time()
        n = len(x)
        Rb = np.asarray(geo["Rb"], float)
        rg = np.asarray(geo["rg"], float)
        rmax = float(Rb.max()) * g
        s0 = float(np.mean(Rb)) * g
        skin = skin_rel * s0
        rc = max(float(np.mean(Rb)) * g, 0.25 * rmax)
        nc = max(int(L / (2.0 * rc)), 3)
        ncz = max(int(Lz / (2.0 * rc)), 3)
        while nc * nc * ncz > 60_000_000 and (nc > 3 or ncz > 3):
            nc, ncz = max(3, (nc * 7) // 8), max(3, (ncz * 7) // 8)
        ncell = nc * nc * ncz
        VM, FM, EM = geo["lv"].shape[1], geo["ln"].shape[1], geo["le"].shape[1]
        gp16 = np.zeros(16)
        gp16[:9] = [L, Lz, Wt, L / nc, Lz / ncz, skin, rmax, g, cosmax]
        gi16 = np.zeros(16, np.int64)
        gi16[:3] = [nc, ncz, n]
        utol = utol_rel * s0 * s0
        ftol = 1e-11 * s0
        half_skin = 0.5 * skin

        def load(J, xs, Qs, ws, vs, st_):
            f = J.f
            _put(f["x"], xs, n)
            _put(f["Q"], Qs, n)
            _put(f["z0"], z0, n)
            _put(f["rb"], Rb * g, n)
            _put(f["Rb"], Rb, n)
            _put(f["rgg"], rg * g, n)
            _put(f["rotm"], rotmode, n)
            _put(f["cone"], np.asarray(cone_on, np.int64), n)
            _put(f["lv"], geo["lv"], n)
            _put(f["ln"], geo["ln"], n)
            _put(f["le"], geo["le"], n)
            _put(f["ef"], geo["lef"], n)
            _put(f["nv"], geo["nv"], n)
            _put(f["nf"], geo["nf"], n)
            _put(f["ne"], geo["ne"], n)
            _put(f["gp"], gp16, 16)
            _put(f["gi"], gi16, 16)
            J.zero_vw()
            if vs is not None:
                _put(f["v"], vs, n)
                _put(f["w"], ws, n)
            _put(f["st"], st_, 8)
        J = _poly_fields(n, ncell, 40 * n, VM, FM, EM)
        load(J, x, Q, None, None, np.array([0.05, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
        steps = 0
        out = (False, 0)
        try:
            while True:
                if should_stop is not None and should_stop():
                    raise InterruptedError
                need = int(J.build())
                if need > J.caps[2]:
                    f = J.f
                    xs, Qs = f["x"].to_numpy()[:n], f["Q"].to_numpy()[:n]
                    vs, ws, st_ = f["v"].to_numpy()[:n], f["w"].to_numpy()[:n], f["st"].to_numpy()
                    J = _poly_fields(n, ncell, need, VM, FM, EM)
                    load(J, xs, Qs, ws, vs, st_)
                    J.build()
                U = float(J.lists_and_forces())
                if ui_out is not None:
                    ui_out[:] = J.f["Ui"].to_numpy()[:n]
                if U / n < utol:
                    out = (True, steps)
                    break
                if progress is not None:
                    progress(steps, U / n / (s0 * s0))
                code = 2
                while steps < max_steps:
                    res = J.fire_step()
                    steps += 1
                    U, f2, d2 = float(res[0]), float(res[1]), float(res[2])
                    if U / n < utol:
                        code = 0
                        break
                    if math.sqrt(f2) < ftol:
                        code = 1
                        break
                    if math.sqrt(d2) > half_skin:
                        code = 3
                        break
                    if (steps & 255) == 0 and should_stop is not None and should_stop():
                        raise InterruptedError
                if ui_out is not None:
                    ui_out[:] = J.f["Ui"].to_numpy()[:n]
                if code != 3 or steps >= max_steps:
                    out = (code == 0, steps)
                    break
        finally:
            x[:] = J.f["x"].to_numpy()[:n]
            Q[:] = J.f["Q"].to_numpy()[:n]
            self.steps += steps
            self.seconds += time.time() - t0
        return out


def _poly_mc_sweeps(self, x, Q, geo, g, rotmode, cone_on, L, Lz, Wt, z0, cosmax, sweeps, rng, pick, nb, B, skin_rel,
                    should_stop=None):
    """generate._poly_mc_run's sweeps on the board (the CPU's _poly_mc_colour): the same draws from rng, the same
    moves; x and Q updated in place. Returns the moves taken."""
    from . import generate as GEN
    t0 = time.time()
    n = len(x)
    Rb = np.asarray(geo["Rb"], float)
    rg = np.asarray(geo["rg"], float)
    rmax = float(Rb.max()) * g
    s0 = float(np.mean(Rb)) * g
    skin = skin_rel * s0
    rc = max(s0, 0.25 * rmax)
    nc = max(int(L / (2.0 * rc)), 3)
    ncz = max(int(Lz / (2.0 * rc)), 3)
    while nc * nc * ncz > 60_000_000 and (nc > 3 or ncz > 3):
        nc, ncz = max(3, (nc * 7) // 8), max(3, (ncz * 7) // 8)
    ncell = nc * nc * ncz
    nbt = int(np.prod(nb))
    VM, FM, EM = geo["lv"].shape[1], geo["ln"].shape[1], geo["le"].shape[1]
    gp16 = np.zeros(16)
    gp16[:9] = [L, Lz, Wt, L / nc, Lz / ncz, skin, rmax, g, cosmax]
    gi16 = np.zeros(16, np.int64)
    gi16[:3] = [nc, ncz, n]
    mcp = np.zeros(16)
    mcp[6:9] = B
    mci = np.zeros(8, np.int64)
    mci[:5] = [nb[0], nb[1], nb[2], len(pick), nbt]

    def load(J, xs, Qs):
        f = J.f
        _put(f["x"], xs, n)
        _put(f["Q"], Qs, n)
        _put(f["z0"], z0, n)
        _put(f["rb"], Rb * g, n)
        _put(f["Rb"], Rb, n)
        _put(f["rgg"], rg * g, n)
        _put(f["rotm"], rotmode, n)
        _put(f["cone"], np.asarray(cone_on, np.int64), n)
        for k_, kk in (("lv", "lv"), ("ln", "ln"), ("le", "le"), ("ef", "lef"), ("nv", "nv"), ("nf", "nf"),
                       ("ne", "ne")):
            _put(f[k_], geo[kk], n)
        _put(f["gp"], gp16, 16)
        _put(f["gi"], gi16, 16)
        _put(f["mcp"], mcp, 16)
        _put(f["mci"], mci, 8)
        _put(f["pk"], np.asarray(pick, np.int64), len(pick))
    J = _poly_fields(n + nbt, ncell, 40 * n, VM, FM, EM, nbt)
    load(J, x, Q)
    step_t = 0.1 * s0
    step_r = 0.1
    taken = 0
    cols = [c for c in range(8) if ((c & 4) == 0 or nb[0] > 1) and ((c & 2) == 0 or nb[1] > 1)
            and ((c & 1) == 0 or nb[2] > 1)]
    try:
        for _s in range(sweeps):
            if should_stop is not None and should_stop():
                raise InterruptedError
            need = int(J.build())
            if need > J.caps[2]:
                xs, Qs = J.f["x"].to_numpy()[:n], J.f["Q"].to_numpy()[:n]
                J = _poly_fields(n + nbt, ncell, need, VM, FM, EM, nbt)
                load(J, xs, Qs)
                J.build()
            J.mc_lists()
            sh, seeds = GEN.poly_board_draws(rng, nb, B)
            J.mc_set(float(sh[0]), float(sh[1]), float(sh[2]), step_t, step_r, 0.5 * skin)
            J.mc_bin()
            for c in cols:
                J.mc_pass(c, int(seeds[c]))
            acc = int(J.mc_taken()[0])
            taken += acc
            rate = acc / max(len(pick), 1)
            if rate > 0.5:
                step_t, step_r = min(step_t * 1.3, 0.5 * skin), min(step_r * 1.3, 0.5)
            elif rate < 0.2:
                step_t, step_r = step_t * 0.7, step_r * 0.7
    finally:
        x[:] = J.f["x"].to_numpy()[:n]
        Q[:] = J.f["Q"].to_numpy()[:n]
        self.seconds += time.time() - t0
    return taken


PolyJamEngine.mc_sweeps = _poly_mc_sweeps


def poly_engine_for(n, log=None):
    """A PolyJamEngine when the polyhedra go to the GPU (or the Taichi CPU kernels, asked for), else None."""
    mode = _mode()
    if mode == "off" or (mode == "auto" and n < POLY_GPU_MIN):
        return None
    arch = _arch(log)
    if arch is None:
        return None
    if arch == "cuda" and not self_check(log):
        return None
    eng = PolyJamEngine()
    eng.arch = arch
    return eng


# =========================================================================
# the exact packing of ellipsoids (generate._ell_minimise: Perram-Wertheim contact function, FIRE on turns)
# =========================================================================
_EF = {}


class _EllFields:
    def __init__(self, nc, cc, lc):
        import taichi as ti
        f64, i32 = ti.f64, ti.i32
        self.caps = (nc, cc, lc)
        fb = ti.FieldsBuilder()

        def fld(dt, shape):
            f = ti.field(dt)
            nd = len(shape) if isinstance(shape, tuple) else 1
            fb.dense([ti.i, ti.ij, ti.ijk][nd - 1], shape).place(f)
            return f
        x = fld(f64, (nc, 3))
        v = fld(f64, (nc, 3))
        w = fld(f64, (nc, 3))
        F = fld(f64, (nc, 3))
        T = fld(f64, (nc, 3))
        xref = fld(f64, (nc, 3))
        Q = fld(f64, (nc, 3, 3))
        z0 = fld(f64, (nc, 3))
        rb = fld(f64, nc)           # bounding radius
        rgg = fld(f64, nc)          # radius of gyration
        Ui = fld(f64, nc)
        rotm = fld(i32, nc)
        cone = fld(i32, nc)
        ax2 = fld(f64, (nc, 3))      # semi-axes squared
        M = fld(f64, (nc, 3, 3))     # shape matrices in the box frame
        cellof = fld(i32, nc)
        corder = fld(i32, nc)
        nbc = fld(i32, nc)
        start = fld(i32, nc + 1)
        lst = fld(i32, lc)
        ccount = fld(i32, cc)
        cfill = fld(i32, cc)
        cstart = fld(i32, cc)
        part_i = fld(i32, max(cc, nc) // CHUNK + 2)
        part_f = fld(f64, 3 * (nc // CHUNK + 2))
        sc = fld(f64, 4)
        st = fld(f64, 8)
        gp = fld(f64, 16)           # L, Lz, Wt, cs, csz, skin, rmax, s0, cosmax
        gi = fld(i32, 16)           # nc, ncz, n
        self.tree = fb.finalize()
        self.f = dict(x=x, v=v, w=w, Q=Q, z0=z0, rb=rb, rgg=rgg, rotm=rotm, cone=cone, ax2=ax2, st=st, gp=gp, gi=gi,
                      Ui=Ui)

        @ti.func
        def scan_into(cnt: ti.template(), out: ti.template(), nitem, part: ti.template()):
            nch = (nitem + CHUNK - 1) // CHUNK
            for cc_ in range(nch):
                lo = cc_ * CHUNK
                hi = ti.min(nitem, lo + CHUNK)
                acc = 0
                for k in range(lo, hi):
                    acc += cnt[k]
                part[cc_] = acc
            ti.loop_config(serialize=True)
            for cc_ in range(1):
                acc = 0
                for q in range(nch):
                    w_ = part[q]
                    part[q] = acc
                    acc += w_
                out[nitem] = acc
            for cc_ in range(nch):
                lo = cc_ * CHUNK
                hi = ti.min(nitem, lo + CHUNK)
                acc = part[cc_]
                for k in range(lo, hi):
                    out[k] = acc
                    acc += cnt[k]

        @ti.func
        def search(i, write):
            L = gp[0]
            Lz = gp[1]
            cs = gp[3]
            csz = gp[4]
            skin = gp[5]
            rmax = gp[6]
            nc_ = gi[0]
            ncz = gi[1]
            k = 0
            cx = int((x[i, 0] % L) / cs) % nc_
            cy = int((x[i, 1] % L) / cs) % nc_
            cz = int((x[i, 2] % Lz) / csz) % ncz
            reach = rb[i] + rmax + skin
            kx = int(ti.ceil(reach / cs - 1e-9))
            kz = int(ti.ceil(reach / csz - 1e-9))
            x0 = cx - kx
            nx_ = 2 * kx + 1
            if 2 * kx + 1 >= nc_:
                x0 = 0
                nx_ = nc_
            z0_ = cz - kz
            nz_ = 2 * kz + 1
            if 2 * kz + 1 >= ncz:
                z0_ = 0
                nz_ = ncz
            y0 = cy - kx
            if 2 * kx + 1 >= nc_:
                y0 = 0
            for jx in range(nx_):
                for jy in range(nx_):
                    for jz in range(nz_):
                        c = (((x0 + jx) % nc_) * nc_ + (y0 + jy) % nc_) * ncz + (z0_ + jz) % ncz
                        for e in range(cstart[c], cstart[c] + ccount[c]):
                            j = corder[e]
                            if j != i:
                                dx = x[i, 0] - x[j, 0]
                                dy = x[i, 1] - x[j, 1]
                                dz = x[i, 2] - x[j, 2]
                                dx -= L * ti.floor(dx / L + 0.5)
                                dy -= L * ti.floor(dy / L + 0.5)
                                dz -= Lz * ti.floor(dz / Lz + 0.5)
                                sr = rb[i] + rb[j] + skin
                                if dx * dx + dy * dy + dz * dz < sr * sr:
                                    if write == 1:
                                        lst[start[i] + k] = j
                                    k += 1
            return k

        @ti.func
        def mats_one(i):
            for p in ti.static(range(3)):
                for q in ti.static(range(3)):
                    s_ = 0.0
                    for k in ti.static(range(3)):
                        s_ += ax2[i, k] * Q[i, k, p] * Q[i, k, q]
                    M[i, p, q] = s_

        @ti.func
        def inv3(C):
            a = C[0, 0]
            b = C[0, 1]
            c = C[0, 2]
            d = C[1, 0]
            e = C[1, 1]
            f = C[1, 2]
            g = C[2, 0]
            h = C[2, 1]
            k = C[2, 2]
            A = e * k - f * h
            B = -(d * k - f * g)
            Cc = d * h - e * g
            det = a * A + b * B + c * Cc
            return ti.Matrix([[A / det, -(b * k - c * h) / det, (b * f - c * e) / det],
                              [B / det, (a * k - c * g) / det, -(a * f - c * d) / det],
                              [Cc / det, -(a * h - b * g) / det, (a * e - b * d) / det]], f64)

        @ti.func
        def pw(r, Ma, Mb):
            """_ell_pw: (F*, lambda*, n = C^-1 r) of the Perram-Wertheim function, Newton on dF/dlambda."""
            lam = 0.5
            for it in range(40):
                C = (1.0 - lam) * Ma + lam * Mb
                Ci = inv3(C)
                n_ = Ci @ r
                Dn = (Mb - Ma) @ n_
                CiDn = Ci @ Dn
                rn = r.dot(n_)
                nDn = n_.dot(Dn)
                DnCiDn = Dn.dot(CiDn)
                F1 = (1.0 - 2.0 * lam) * rn - lam * (1.0 - lam) * nDn
                F2 = -2.0 * rn - 2.0 * (1.0 - 2.0 * lam) * nDn + 2.0 * lam * (1.0 - lam) * DnCiDn
                if F2 >= 0.0:
                    F2 = -1e-300
                new = lam - F1 / F2
                if new <= 0.0:
                    new = 0.5 * lam
                elif new >= 1.0:
                    new = 0.5 * (lam + 1.0)
                done = ti.abs(new - lam) < 1e-12
                lam = new
                if done:
                    break
            C = (1.0 - lam) * Ma + lam * Mb
            Ci = inv3(C)
            out = Ci @ r
            Fs = lam * (1.0 - lam) * r.dot(out)
            return ti.Vector([Fs, lam, out[0], out[1], out[2]])

        @ti.func
        def rotate(i, ax, ay, az):
            ang = ti.sqrt(ax * ax + ay * ay + az * az)
            if ang >= 1e-15:
                ux = ax / ang
                uy = ay / ang
                uz = az / ang
                ca = ti.cos(ang)
                sa = ti.sin(ang)
                oc = 1.0 - ca
                q00 = ca + ux * ux * oc
                q01 = ux * uy * oc - uz * sa
                q02 = ux * uz * oc + uy * sa
                q10 = uy * ux * oc + uz * sa
                q11 = ca + uy * uy * oc
                q12 = uy * uz * oc - ux * sa
                q20 = uz * ux * oc - uy * sa
                q21 = uz * uy * oc + ux * sa
                q22 = ca + uz * uz * oc
                for r in ti.static(range(3)):
                    a0 = Q[i, r, 0]
                    a1 = Q[i, r, 1]
                    a2 = Q[i, r, 2]
                    Q[i, r, 0] = q00 * a0 + q01 * a1 + q02 * a2
                    Q[i, r, 1] = q10 * a0 + q11 * a1 + q12 * a2
                    Q[i, r, 2] = q20 * a0 + q21 * a1 + q22 * a2
                nz0 = ti.sqrt(Q[i, 2, 0] ** 2 + Q[i, 2, 1] ** 2 + Q[i, 2, 2] ** 2)
                for c in ti.static(range(3)):
                    Q[i, 2, c] /= nz0
                dp = Q[i, 0, 0] * Q[i, 2, 0] + Q[i, 0, 1] * Q[i, 2, 1] + Q[i, 0, 2] * Q[i, 2, 2]
                for c in ti.static(range(3)):
                    Q[i, 0, c] -= dp * Q[i, 2, c]
                nx0 = ti.sqrt(Q[i, 0, 0] ** 2 + Q[i, 0, 1] ** 2 + Q[i, 0, 2] ** 2)
                for c in ti.static(range(3)):
                    Q[i, 0, c] /= nx0
                Q[i, 1, 0] = Q[i, 2, 1] * Q[i, 0, 2] - Q[i, 2, 2] * Q[i, 0, 1]
                Q[i, 1, 1] = Q[i, 2, 2] * Q[i, 0, 0] - Q[i, 2, 0] * Q[i, 0, 2]
                Q[i, 1, 2] = Q[i, 2, 0] * Q[i, 0, 1] - Q[i, 2, 1] * Q[i, 0, 0]

        @ti.func
        def cone_back(i, cosmax):
            zx = Q[i, 2, 0]
            zy = Q[i, 2, 1]
            zz = Q[i, 2, 2]
            c = zx * z0[i, 0] + zy * z0[i, 1] + zz * z0[i, 2]
            if c < cosmax:
                ax = zy * z0[i, 2] - zz * z0[i, 1]
                ay = zz * z0[i, 0] - zx * z0[i, 2]
                az = zx * z0[i, 1] - zy * z0[i, 0]
                sn = ti.sqrt(ax * ax + ay * ay + az * az)
                if sn >= 1e-15:
                    ang = ti.atan2(sn, c) - ti.acos(cosmax)
                    rotate(i, ax / sn * ang, ay / sn * ang, az / sn * ang)

        @ti.func
        def rules(i, cosmax):
            """_ell_torque_rule, then _ell_cone_push for a particle kept in its cone."""
            m = rotm[i]
            if m < 0:
                T[i, 0] = 0.0
                T[i, 1] = 0.0
                T[i, 2] = 0.0
            elif m == 1 or m == 2:
                zx = Q[i, 2, 0]
                zy = Q[i, 2, 1]
                zz = Q[i, 2, 2]
                sp = T[i, 0] * zx + T[i, 1] * zy + T[i, 2] * zz
                tz = T[i, 2]
                T[i, 0] = sp * zx
                T[i, 1] = sp * zy
                T[i, 2] = sp * zz
                if m == 2:
                    T[i, 2] += tz - sp * zz * zz
            if cone[i] == 1 and cosmax > -1.0:
                zx = Q[i, 2, 0]
                zy = Q[i, 2, 1]
                zz = Q[i, 2, 2]
                c = zx * z0[i, 0] + zy * z0[i, 1] + zz * z0[i, 2]
                if c <= cosmax + 1e-9:
                    kx = z0[i, 1] * zz - z0[i, 2] * zy
                    ky = z0[i, 2] * zx - z0[i, 0] * zz
                    kz = z0[i, 0] * zy - z0[i, 1] * zx
                    kn = ti.sqrt(kx * kx + ky * ky + kz * kz)
                    if kn >= 1e-15:
                        kx /= kn
                        ky /= kn
                        kz /= kn
                        tk = T[i, 0] * kx + T[i, 1] * ky + T[i, 2] * kz
                        if tk > 0.0:
                            T[i, 0] -= tk * kx
                            T[i, 1] -= tk * ky
                            T[i, 2] -= tk * kz
                        wk = w[i, 0] * kx + w[i, 1] * ky + w[i, 2] * kz
                        if wk > 0.0:
                            w[i, 0] -= wk * kx
                            w[i, 1] -= wk * ky
                            w[i, 2] -= wk * kz

        @ti.func
        def force_one(i, s0, L, Lz, Wt):
            fx = 0.0
            fy = 0.0
            fz = 0.0
            tx = 0.0
            ty = 0.0
            tz = 0.0
            u = 0.0
            Ma = ti.Matrix([[M[i, 0, 0], M[i, 0, 1], M[i, 0, 2]], [M[i, 1, 0], M[i, 1, 1], M[i, 1, 2]],
                            [M[i, 2, 0], M[i, 2, 1], M[i, 2, 2]]], f64)
            for q in range(start[i], start[i + 1]):
                j = lst[q]
                dx = x[j, 0] - x[i, 0]
                dy = x[j, 1] - x[i, 1]
                dz = x[j, 2] - x[i, 2]
                dx -= L * ti.floor(dx / L + 0.5)
                dy -= L * ti.floor(dy / L + 0.5)
                dz -= Lz * ti.floor(dz / Lz + 0.5)
                d2 = dx * dx + dy * dy + dz * dz
                sb = rb[i] + rb[j]
                if d2 < sb * sb:
                    if d2 < 1e-24 * sb * sb:
                        dx = 1e-6 * sb if i < j else -1e-6 * sb
                    Mb = ti.Matrix([[M[j, 0, 0], M[j, 0, 1], M[j, 0, 2]], [M[j, 1, 0], M[j, 1, 1], M[j, 1, 2]],
                                    [M[j, 2, 0], M[j, 2, 1], M[j, 2, 2]]], f64)
                    res = pw(ti.Vector([dx, dy, dz], f64), Ma, Mb)
                    Fs = res[0]
                    if Fs < 1.0:
                        lam = res[1]
                        n0 = res[2]
                        n1 = res[3]
                        n2 = res[4]
                        mu = ti.sqrt(ti.max(Fs, 1e-30))
                        ov = 1.0 - mu
                        u += 0.25 * s0 * s0 * ov * ov
                        c = s0 * s0 * ov * lam * (1.0 - lam) / mu
                        fx -= c * n0
                        fy -= c * n1
                        fz -= c * n2
                        mx = Ma[0, 0] * n0 + Ma[0, 1] * n1 + Ma[0, 2] * n2
                        my = Ma[1, 0] * n0 + Ma[1, 1] * n1 + Ma[1, 2] * n2
                        mz = Ma[2, 0] * n0 + Ma[2, 1] * n1 + Ma[2, 2] * n2
                        ct = s0 * s0 * ov / mu * lam * (1.0 - lam) * (1.0 - lam)
                        tx -= ct * (my * n2 - mz * n1)
                        ty -= ct * (mz * n0 - mx * n2)
                        tz -= ct * (mx * n1 - my * n0)
            if Wt > 0.0:
                hz = ti.sqrt(M[i, 2, 2])
                for side in range(2):
                    ov = hz - x[i, 2]
                    if side == 1:
                        ov = x[i, 2] + hz - Wt
                    if ov > 0.0:
                        u += 0.5 * ov * ov
                        if side == 0:
                            fz += ov
                        else:
                            fz -= ov
                        tx -= ov * M[i, 1, 2] / hz
                        ty += ov * M[i, 0, 2] / hz
            F[i, 0] = fx
            F[i, 1] = fy
            F[i, 2] = fz
            T[i, 0] = tx
            T[i, 1] = ty
            T[i, 2] = tz
            Ui[i] = u

        @ti.func
        def energy(n):
            nch = (n + CHUNK - 1) // CHUNK
            for cc_ in range(nch):
                s_ = 0.0
                for i in range(cc_ * CHUNK, ti.min(n, cc_ * CHUNK + CHUNK)):
                    s_ += Ui[i]
                part_f[cc_] = s_
            ti.loop_config(serialize=True)
            for cc_ in range(1):
                U = 0.0
                for q in range(nch):
                    U += part_f[q]
                sc[2] = U

        @ti.kernel
        def build() -> i32:
            L = gp[0]
            Lz = gp[1]
            nc_ = gi[0]
            ncz = gi[1]
            n = gi[2]
            ncell = nc_ * nc_ * ncz
            for i in range(n):
                x[i, 0] = x[i, 0] % L
                x[i, 1] = x[i, 1] % L
                if gp[2] <= 0.0:
                    x[i, 2] = x[i, 2] % Lz
            for c in range(ncell):
                ccount[c] = 0
                cfill[c] = 0
            for i in range(n):
                cx = int((x[i, 0] % L) / gp[3]) % nc_
                cy = int((x[i, 1] % L) / gp[3]) % nc_
                cz = int((x[i, 2] % Lz) / gp[4]) % ncz
                c = (cx * nc_ + cy) * ncz + cz
                cellof[i] = c
                ti.atomic_add(ccount[c], 1)
            scan_into(ccount, cstart, ncell, part_i)
            for i in range(n):
                c = cellof[i]
                k = ti.atomic_add(cfill[c], 1)
                corder[cstart[c] + k] = i
            for c in range(ncell):
                lo = cstart[c]
                for p in range(1, ccount[c]):
                    w_ = corder[lo + p]
                    q = p - 1
                    while q >= 0:
                        if corder[lo + q] >= w_:
                            break
                        corder[lo + q + 1] = corder[lo + q]
                        q -= 1
                    corder[lo + q + 1] = w_
            for i in range(n):
                nbc[i] = search(i, 0)
            scan_into(nbc, start, n, part_i)
            return start[n]

        @ti.kernel
        def lists_and_forces() -> f64:
            n = gi[2]
            for i in range(n):
                search(i, 1)
            for i in range(n):
                for k in ti.static(range(3)):
                    xref[i, k] = x[i, k]
            for i in range(n):
                mats_one(i)
            for i in range(n):
                force_one(i, gp[7], gp[0], gp[1], gp[2])
                rules(i, gp[8])
            energy(n)
            return sc[2]

        @ti.kernel
        def fire_step() -> ti.types.vector(3, f64):
            n = gi[2]
            nch = (n + CHUNK - 1) // CHUNK
            L = gp[0]
            Lz = gp[1]
            Wt = gp[2]
            s0 = gp[7]
            cosmax = gp[8]
            sc[0] = 0.0
            sc[1] = 0.0
            for cc_ in range(nch):
                P = 0.0
                vn = 0.0
                fn = 0.0
                for i in range(cc_ * CHUNK, ti.min(n, cc_ * CHUNK + CHUNK)):
                    for k in ti.static(range(3)):
                        P += F[i, k] * v[i, k] + T[i, k] / rgg[i] * w[i, k]
                        vn += v[i, k] * v[i, k] + w[i, k] * w[i, k]
                        fn += F[i, k] * F[i, k] + (T[i, k] / rgg[i]) ** 2
                part_f[3 * cc_] = P
                part_f[3 * cc_ + 1] = vn
                part_f[3 * cc_ + 2] = fn
            ti.loop_config(serialize=True)
            for cc_ in range(1):
                P = 0.0
                vn = 0.0
                fn = 0.0
                for q in range(nch):
                    P += part_f[3 * q]
                    vn += part_f[3 * q + 1]
                    fn += part_f[3 * q + 2]
                dt = st[0]
                a = st[1]
                since = st[2]
                if P > 0.0:
                    st[3] = 1.0
                    st[4] = ti.sqrt(vn) / ti.max(ti.sqrt(fn), 1e-300)
                    st[5] = a
                    if since > 5:
                        dt = ti.min(dt * 1.1, 0.25)
                        a *= 0.99
                    since += 1
                else:
                    st[3] = 0.0
                    dt *= 0.5
                    a = 0.1
                    since = 0
                st[0] = dt
                st[1] = a
                st[2] = since
            for i in range(n):
                dt = st[0]
                for k in ti.static(range(3)):
                    if st[3] > 0.5:
                        v[i, k] = (1.0 - st[5]) * v[i, k] + st[5] * F[i, k] * st[4]
                        w[i, k] = (1.0 - st[5]) * w[i, k] + st[5] * T[i, k] / rgg[i] * st[4]
                    else:
                        v[i, k] = 0.0
                        w[i, k] = 0.0
                    v[i, k] += F[i, k] * dt
                    w[i, k] += T[i, k] / rgg[i] * dt
                    x[i, k] += v[i, k] * dt
                rotate(i, w[i, 0] * dt / rgg[i], w[i, 1] * dt / rgg[i], w[i, 2] * dt / rgg[i])
                if cone[i] == 1 and cosmax > -1.0:
                    cone_back(i, cosmax)
                ex = x[i, 0] - xref[i, 0]
                ey = x[i, 1] - xref[i, 1]
                ez = x[i, 2] - xref[i, 2]
                ti.atomic_max(sc[0], ex * ex + ey * ey + ez * ez)
            for i in range(n):
                mats_one(i)
            for i in range(n):
                force_one(i, s0, L, Lz, Wt)
                rules(i, cosmax)
                fi = F[i, 0] ** 2 + F[i, 1] ** 2 + F[i, 2] ** 2 + (T[i, 0] ** 2 + T[i, 1] ** 2 + T[i, 2] ** 2) / rgg[i] ** 2
                ti.atomic_max(sc[1], fi)
            energy(n)
            return ti.Vector([sc[2], sc[1], sc[0]])

        @ti.kernel
        def zero_vw():
            for i in range(gi[2]):
                for k in ti.static(range(3)):
                    v[i, k] = 0.0
                    w[i, k] = 0.0
                    F[i, k] = 0.0
                    T[i, k] = 0.0

        self.build = build
        self.lists_and_forces = lists_and_forces
        self.fire_step = fire_step
        self.zero_vw = zero_vw
        self.prog = _prog()

    def fits(self, *need):
        return all(a >= b for a, b in zip(self.caps, need))

    def destroy(self):
        try:
            self.tree.destroy()
        except Exception:                                      # noqa: BLE001
            pass




def _ell_fields(n, ncell, nlist):
    need = (_cap(n, 1024), _cap(ncell, 4096), _cap(nlist, 65536))
    cur = _EF.get("obj")
    if cur is not None and cur.prog == _prog() and cur.fits(*need):
        return cur
    if cur is not None and cur.prog == _prog():
        cur.destroy()
        need = tuple(max(a, b) for a, b in zip(need, cur.caps))
    _EF["obj"] = _EllFields(*need)
    return _EF["obj"]


class EllJamEngine:
    """generate._ell_minimise on the Taichi backend (ellipsoids, Perram-Wertheim contact function)."""

    def __init__(self):
        self.steps = 0
        self.seconds = 0.0

    def minimise(self, x, Q, semi, rotmode, L, Lz, Wt, z0, cosmax, max_steps, utol_rel, skin_rel, should_stop=None,
                 progress=None):
        t0 = time.time()
        n = len(x)
        semi = np.asarray(semi, float)
        ax2 = semi ** 2
        Rb = semi.max(axis=1)
        rg = np.sqrt(np.mean(semi ** 2, axis=1))
        s0 = float(np.mean(2.0 * np.cbrt(semi.prod(axis=1))))
        rmax = float(Rb.max())
        skin = skin_rel * float(np.mean(semi.min(axis=1)))
        rc = max(float(np.mean(Rb)), 0.25 * rmax)
        nc = max(int(L / (2.0 * rc)), 3)
        ncz = max(int(Lz / (2.0 * rc)), 3)
        while nc * nc * ncz > 60_000_000 and (nc > 3 or ncz > 3):
            nc, ncz = max(3, (nc * 7) // 8), max(3, (ncz * 7) // 8)
        ncell = nc * nc * ncz
        gp16 = np.zeros(16)
        gp16[:9] = [L, Lz, Wt, L / nc, Lz / ncz, skin, rmax, s0, cosmax]
        gi16 = np.zeros(16, np.int64)
        gi16[:3] = [nc, ncz, n]
        utol = utol_rel * s0 * s0
        ftol = 1e-11 * s0
        half_skin = 0.5 * skin
        cone_on = (np.asarray(rotmode) == 0).astype(np.int64)

        def load(J, xs, Qs, ws, vs, st_):
            f = J.f
            _put(f["x"], xs, n)
            _put(f["Q"], Qs, n)
            _put(f["z0"], z0, n)
            _put(f["rb"], Rb, n)
            _put(f["rgg"], rg, n)
            _put(f["rotm"], rotmode, n)
            _put(f["cone"], cone_on, n)
            _put(f["ax2"], ax2, n)
            _put(f["gp"], gp16, 16)
            _put(f["gi"], gi16, 16)
            J.zero_vw()
            if vs is not None:
                _put(f["v"], vs, n)
                _put(f["w"], ws, n)
            _put(f["st"], st_, 8)
        J = _ell_fields(n, ncell, 40 * n)
        load(J, x, Q, None, None, np.array([0.05, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
        steps = 0
        out = (False, 0)
        try:
            while True:
                if should_stop is not None and should_stop():
                    raise InterruptedError
                need = int(J.build())
                if need > J.caps[2]:
                    f = J.f
                    xs, Qs = f["x"].to_numpy()[:n], f["Q"].to_numpy()[:n]
                    vs, ws, st_ = f["v"].to_numpy()[:n], f["w"].to_numpy()[:n], f["st"].to_numpy()
                    J = _ell_fields(n, ncell, need)
                    load(J, xs, Qs, ws, vs, st_)
                    J.build()
                U = float(J.lists_and_forces())
                if U / n < utol:
                    out = (True, steps)
                    break
                if progress is not None:
                    progress(steps, U / n / (s0 * s0))
                code = 2
                while steps < max_steps:
                    res = J.fire_step()
                    steps += 1
                    U, f2, d2 = float(res[0]), float(res[1]), float(res[2])
                    if U / n < utol:
                        code = 0
                        break
                    if math.sqrt(f2) < ftol:
                        code = 1
                        break
                    if math.sqrt(d2) > half_skin:
                        code = 3
                        break
                    if (steps & 255) == 0 and should_stop is not None and should_stop():
                        raise InterruptedError
                if code != 3 or steps >= max_steps:
                    out = (code == 0, steps)
                    break
        finally:
            x[:] = J.f["x"].to_numpy()[:n]
            Q[:] = J.f["Q"].to_numpy()[:n]
            self.steps += steps
            self.seconds += time.time() - t0
        return out


def ell_engine_for(n, log=None):
    """An EllJamEngine when the ellipsoids go to the GPU (or the Taichi CPU kernels, asked for), else None."""
    mode = _mode()
    if mode == "off" or (mode == "auto" and n < POLY_GPU_MIN):
        return None
    arch = _arch(log)
    if arch is None:
        return None
    if arch == "cuda" and not self_check(log):
        return None
    eng = EllJamEngine()
    eng.arch = arch
    return eng


# =========================================================================
# the jamming of aligned cylinders (generate._cyl_minimise)
# =========================================================================
class _CylFields:
    """Fields and kernels of the jamming of cylinders along z (generate._cyl_minimise)."""

    def __init__(self, nc, cc, lc):
        import taichi as ti
        f64, i32 = ti.f64, ti.i32
        self.caps = (nc, cc, lc)
        fb = ti.FieldsBuilder()

        def fld(dt, shape):
            f = ti.field(dt)
            fb.dense(ti.ij if isinstance(shape, tuple) else ti.i, shape).place(f)
            return f
        x = fld(f64, (nc, 3))
        v = fld(f64, (nc, 3))
        F = fld(f64, (nc, 3))
        xref = fld(f64, (nc, 3))
        r = fld(f64, nc)            # radius
        hl = fld(f64, nc)           # half length
        wh = fld(f64, nc)           # half extent along z at the film's walls
        rb = fld(f64, nc)           # bounding sphere
        Ui = fld(f64, nc)
        cellof = fld(i32, nc)
        corder = fld(i32, nc)
        nbc = fld(i32, nc)
        start = fld(i32, nc + 1)
        lst = fld(i32, lc)
        ccount = fld(i32, cc)
        cfill = fld(i32, cc)
        cstart = fld(i32, cc)
        part_i = fld(i32, max(cc, nc) // CHUNK + 2)
        part_f = fld(f64, 3 * (nc // CHUNK + 2))
        sc = fld(f64, 4)
        st = fld(f64, 8)
        gp = fld(f64, 16)
        gi = fld(i32, 16)
        self.tree = fb.finalize()
        self.f = dict(x=x, v=v, r=r, hl=hl, wh=wh, rb=rb, st=st, gp=gp, gi=gi)

        @ti.func
        def scan_into(cnt: ti.template(), out: ti.template(), nitem, part: ti.template()):
            """out[k] = sum of cnt before k (out[nitem] the total), in fixed chunks."""
            nch = (nitem + CHUNK - 1) // CHUNK
            for cc_ in range(nch):
                lo = cc_ * CHUNK
                hi = ti.min(nitem, lo + CHUNK)
                acc = 0
                for k in range(lo, hi):
                    acc += cnt[k]
                part[cc_] = acc
            ti.loop_config(serialize=True)
            for cc_ in range(1):
                acc = 0
                for q in range(nch):
                    w = part[q]
                    part[q] = acc
                    acc += w
                out[nitem] = acc
            for cc_ in range(nch):
                lo = cc_ * CHUNK
                hi = ti.min(nitem, lo + CHUNK)
                acc = part[cc_]
                for k in range(lo, hi):
                    out[k] = acc
                    acc += cnt[k]

        @ti.func
        def search(i, write):
            """The neighbours of sphere i in the cells' order: counted, or written from start[i]."""
            L = gp[0]
            Lz = gp[1]
            cs = gp[3]
            csz = gp[4]
            skin = gp[5]
            rmax = gp[6]
            nc_ = gi[0]
            ncz = gi[1]
            k = 0
            cx = int((x[i, 0] % L) / cs) % nc_
            cy = int((x[i, 1] % L) / cs) % nc_
            cz = int((x[i, 2] % Lz) / csz) % ncz
            reach = rb[i] + rmax + skin
            kx = int(ti.ceil(reach / cs - 1e-9))
            kz = int(ti.ceil(reach / csz - 1e-9))
            x0 = cx - kx
            nx_ = 2 * kx + 1
            if 2 * kx + 1 >= nc_:
                x0 = 0
                nx_ = nc_
            z0 = cz - kz
            nz_ = 2 * kz + 1
            if 2 * kz + 1 >= ncz:
                z0 = 0
                nz_ = ncz
            y0 = cy - kx
            if 2 * kx + 1 >= nc_:
                y0 = 0
            for jx in range(nx_):
                for jy in range(nx_):
                    for jz in range(nz_):
                        c = (((x0 + jx) % nc_) * nc_ + (y0 + jy) % nc_) * ncz + (z0 + jz) % ncz
                        for e in range(cstart[c], cstart[c] + ccount[c]):
                            j = corder[e]
                            if j != i:
                                dx = x[i, 0] - x[j, 0]
                                dy = x[i, 1] - x[j, 1]
                                dz = x[i, 2] - x[j, 2]
                                dx -= L * ti.floor(dx / L + 0.5)
                                dy -= L * ti.floor(dy / L + 0.5)
                                dz -= Lz * ti.floor(dz / Lz + 0.5)
                                sr = rb[i] + rb[j] + skin
                                if dx * dx + dy * dy + dz * dz < sr * sr:
                                    if write == 1:
                                        lst[start[i] + k] = j
                                    k += 1
            return k

        @ti.kernel
        def build() -> i32:
            """Wraps the centres, sorts them into cells and counts every sphere's neighbours; returns the entries
            the lists need (gp: L, Lz, Wt, cs, csz, skin, rmax; gi: nc, ncz, n)."""
            L = gp[0]
            Lz = gp[1]
            nc_ = gi[0]
            ncz = gi[1]
            n = gi[2]
            ncell = nc_ * nc_ * ncz
            for i in range(n):
                x[i, 0] = x[i, 0] % L
                x[i, 1] = x[i, 1] % L
                if gp[2] <= 0.0:
                    x[i, 2] = x[i, 2] % Lz
            for c in range(ncell):
                ccount[c] = 0
                cfill[c] = 0
            for i in range(n):
                cx = int((x[i, 0] % L) / gp[3]) % nc_
                cy = int((x[i, 1] % L) / gp[3]) % nc_
                cz = int((x[i, 2] % Lz) / gp[4]) % ncz
                c = (cx * nc_ + cy) * ncz + cz
                cellof[i] = c
                ti.atomic_add(ccount[c], 1)
            scan_into(ccount, cstart, ncell, part_i)
            for i in range(n):
                c = cellof[i]
                k = ti.atomic_add(cfill[c], 1)
                corder[cstart[c] + k] = i
            for c in range(ncell):
                lo = cstart[c]
                for p in range(1, ccount[c]):
                    w = corder[lo + p]
                    q = p - 1
                    while q >= 0:
                        if corder[lo + q] >= w:
                            break
                        corder[lo + q + 1] = corder[lo + q]
                        q -= 1
                    corder[lo + q + 1] = w
            for i in range(n):
                nbc[i] = search(i, 0)
            scan_into(nbc, start, n, part_i)
            return start[n]

        @ti.func
        def force_one(i, L, Lz, Wt):
            fx = 0.0
            fy = 0.0
            fz = 0.0
            u = 0.0
            for q in range(start[i], start[i + 1]):
                j = lst[q]
                dx = x[i, 0] - x[j, 0]
                dy = x[i, 1] - x[j, 1]
                dz = x[i, 2] - x[j, 2]
                dx -= L * ti.floor(dx / L + 0.5)
                dy -= L * ti.floor(dy / L + 0.5)
                dz -= Lz * ti.floor(dz / Lz + 0.5)
                rp = ti.sqrt(dx * dx + dy * dy)
                orr = r[i] + r[j] - rp
                oz = hl[i] + hl[j] - ti.abs(dz)
                if orr > 0.0 and oz > 0.0:
                    ssum = orr + oz
                    m = orr * oz / ssum
                    u += 0.25 * m * m
                    fr = m * (oz / ssum) ** 2
                    fa = m * (orr / ssum) ** 2
                    if rp < 1e-12 * (r[i] + r[j]):
                        dx = 1e-6 if i < j else -1e-6
                        dy = 0.0
                        rp = 1e-6
                    fx += fr * dx / rp
                    fy += fr * dy / rp
                    if dz > 0.0:
                        fz += fa
                    elif dz < 0.0:
                        fz -= fa
                    else:
                        fz += fa if i < j else -fa
            if Wt > 0.0:
                lo = wh[i] - x[i, 2]
                if lo > 0.0:
                    u += 0.5 * lo * lo
                    fz += lo
                hi = x[i, 2] + wh[i] - Wt
                if hi > 0.0:
                    u += 0.5 * hi * hi
                    fz -= hi
            F[i, 0] = fx
            F[i, 1] = fy
            F[i, 2] = fz
            Ui[i] = u

        @ti.func
        def energy(n):
            nch = (n + CHUNK - 1) // CHUNK
            for cc_ in range(nch):
                s_ = 0.0
                for i in range(cc_ * CHUNK, ti.min(n, cc_ * CHUNK + CHUNK)):
                    s_ += Ui[i]
                part_f[cc_] = s_
            ti.loop_config(serialize=True)
            for cc_ in range(1):
                U = 0.0
                for q in range(nch):
                    U += part_f[q]
                sc[2] = U

        @ti.kernel
        def lists_and_forces() -> f64:
            """Writes the lists, keeps the positions they were made at, and the forces; returns the energy."""
            n = gi[2]
            for i in range(n):
                search(i, 1)
            for i in range(n):
                for k in ti.static(range(3)):
                    xref[i, k] = x[i, k]
            for i in range(n):
                force_one(i, gp[0], gp[1], gp[2])
            energy(n)
            return sc[2]

        @ti.kernel
        def fire_step() -> ti.types.vector(3, f64):
            """One step of _jam_fire: the FIRE mixing, the move and the new forces. st = [dt, alpha, steps since the
            last uphill step, mixing on, scale, alpha used]; returns (energy, largest squared force, largest squared
            move since the lists)."""
            n = gi[2]
            nch = (n + CHUNK - 1) // CHUNK
            L = gp[0]
            Lz = gp[1]
            Wt = gp[2]
            sc[0] = 0.0
            sc[1] = 0.0
            for cc_ in range(nch):
                P = 0.0
                vn = 0.0
                fn = 0.0
                for i in range(cc_ * CHUNK, ti.min(n, cc_ * CHUNK + CHUNK)):
                    for k in ti.static(range(3)):
                        P += F[i, k] * v[i, k]
                        vn += v[i, k] * v[i, k]
                        fn += F[i, k] * F[i, k]
                part_f[3 * cc_] = P
                part_f[3 * cc_ + 1] = vn
                part_f[3 * cc_ + 2] = fn
            ti.loop_config(serialize=True)
            for cc_ in range(1):
                P = 0.0
                vn = 0.0
                fn = 0.0
                for q in range(nch):
                    P += part_f[3 * q]
                    vn += part_f[3 * q + 1]
                    fn += part_f[3 * q + 2]
                dt = st[0]
                a = st[1]
                since = st[2]
                if P > 0.0:
                    st[3] = 1.0
                    st[4] = ti.sqrt(vn) / ti.max(ti.sqrt(fn), 1e-300)
                    st[5] = a
                    if since > 5:
                        dt = ti.min(dt * 1.1, 0.25)
                        a *= 0.99
                    since += 1
                else:
                    st[3] = 0.0
                    dt *= 0.5
                    a = 0.1
                    since = 0
                st[0] = dt
                st[1] = a
                st[2] = since
            for i in range(n):
                dt = st[0]
                for k in ti.static(range(3)):
                    if st[3] > 0.5:
                        v[i, k] = (1.0 - st[5]) * v[i, k] + st[5] * F[i, k] * st[4]
                    else:
                        v[i, k] = 0.0
                    v[i, k] += F[i, k] * dt
                    x[i, k] += v[i, k] * dt
                ex = x[i, 0] - xref[i, 0]
                ey = x[i, 1] - xref[i, 1]
                ez = x[i, 2] - xref[i, 2]
                ti.atomic_max(sc[0], ex * ex + ey * ey + ez * ez)
            for i in range(n):
                force_one(i, L, Lz, Wt)
                ti.atomic_max(sc[1], F[i, 0] ** 2 + F[i, 1] ** 2 + F[i, 2] ** 2)
            energy(n)
            return ti.Vector([sc[2], sc[1], sc[0]])

        @ti.kernel
        def zero_v():
            for i in range(gi[2]):
                for k in ti.static(range(3)):
                    v[i, k] = 0.0
                    F[i, k] = 0.0

        self.build = build
        self.lists_and_forces = lists_and_forces
        self.fire_step = fire_step
        self.zero_v = zero_v
        self.prog = _prog()

    def fits(self, nc, cc, lc):
        return all(a >= b for a, b in zip(self.caps, (nc, cc, lc)))

    def destroy(self):
        try:
            self.tree.destroy()
        except Exception:                                      # noqa: BLE001
            pass




_CF = {}


def _cyl_fields(n, ncell, nlist):
    need = (_cap(n, 4096), _cap(ncell, 4096), _cap(nlist, 65536))
    cur = _CF.get("obj")
    if cur is not None and cur.prog == _prog() and cur.fits(*need):
        return cur
    if cur is not None and cur.prog == _prog():
        cur.destroy()
        need = tuple(max(a, b) for a, b in zip(need, cur.caps))
    _CF["obj"] = _CylFields(*need)
    return _CF["obj"]


class CylJamEngine:
    """generate._cyl_minimise on the Taichi backend (cylinders along z, the smooth min of radial and axial overlap)."""

    def __init__(self):
        self.steps = 0
        self.seconds = 0.0

    def minimise(self, x, rad, hl, L, Lz, Wt, wall_h, max_steps, utol_rel, skin_rel, should_stop=None, progress=None):
        t0 = time.time()
        n = len(rad)
        rad = np.ascontiguousarray(rad, np.float64)
        hl = np.ascontiguousarray(hl, np.float64)
        rb = np.sqrt(rad * rad + hl * hl)
        rm = float(np.mean(rad))
        rmax = float(rb.max())
        skin = skin_rel * rm
        rc = max(float(np.mean(rb)), 0.25 * rmax)
        nc = max(int(L / (2.0 * rc)), 3)
        ncz = max(int(Lz / (2.0 * rc)), 3)
        while nc * nc * ncz > 60_000_000 and (nc > 3 or ncz > 3):
            nc, ncz = max(3, (nc * 7) // 8), max(3, (ncz * 7) // 8)
        ncell = nc * nc * ncz
        gp16 = np.zeros(16)
        gp16[:7] = [L, Lz, Wt, L / nc, Lz / ncz, skin, rmax]
        gi16 = np.zeros(16, np.int64)
        gi16[:3] = [nc, ncz, n]
        J = _cyl_fields(n, ncell, 32 * n)
        utol = utol_rel * rm * rm
        ftol = 1e-11 * rm
        half_skin = 0.5 * skin

        def load(J_, xs, st_):
            f = J_.f
            _put(f["x"], xs, n)
            _put(f["r"], rad, n)
            _put(f["hl"], hl, n)
            _put(f["wh"], np.asarray(wall_h, float), n)
            _put(f["rb"], rb, n)
            _put(f["gp"], gp16, 16)
            _put(f["gi"], gi16, 16)
            J_.zero_v()
            _put(f["st"], st_, 8)
        load(J, np.ascontiguousarray(x, np.float64), np.array([0.05, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
        steps = 0
        out = (False, 0)
        try:
            while True:
                if should_stop is not None and should_stop():
                    raise InterruptedError
                need = int(J.build())
                if need > J.caps[2]:
                    xs, v_now, st_now = J.f["x"].to_numpy()[:n], J.f["v"].to_numpy()[:n], J.f["st"].to_numpy()
                    J = _cyl_fields(n, ncell, need)
                    load(J, xs, st_now)
                    _put(J.f["v"], v_now, n)
                    J.build()
                U = float(J.lists_and_forces())
                if U / n < utol:
                    out = (True, steps)
                    break
                if progress is not None:
                    progress(steps, U / n / (rm * rm))
                code = 2
                while steps < max_steps:
                    res = J.fire_step()
                    steps += 1
                    U, f2, d2 = float(res[0]), float(res[1]), float(res[2])
                    if U / n < utol:
                        code = 0
                        break
                    if math.sqrt(f2) < ftol:
                        code = 1
                        break
                    if math.sqrt(d2) > half_skin:
                        code = 3
                        break
                    if (steps & 255) == 0 and should_stop is not None and should_stop():
                        raise InterruptedError
                if code != 3 or steps >= max_steps:
                    out = (code == 0, steps)
                    break
        finally:
            x[:] = J.f["x"].to_numpy()[:n]
            self.steps += steps
            self.seconds += time.time() - t0
        return out


def cyl_engine_for(n, log=None):
    """A CylJamEngine when the aligned cylinders go to the GPU (or the Taichi CPU kernels, asked for), else None."""
    mode = _mode()
    if mode == "off" or (mode == "auto" and n < JAM_GPU_MIN):
        return None
    arch = _arch(log)
    if arch is None:
        return None
    if arch == "cuda" and not self_check(log):
        return None
    eng = CylJamEngine()
    eng.arch = arch
    return eng



# =========================================================================
# the hard-sphere Monte-Carlo moves (generate.mc_sweeps, mc_compress), as HPMC makes them on a GPU
# =========================================================================
# HPMC (Anderson, Irrgang & Glotzer 2016, Comput. Phys. Commun. 204, 21-30) moves hard particles on a GPU in the cells of a 3D chess board: cells at
# least as wide as the largest contact distance, coloured in 8 (2 along every split axis); the cells of one colour take
# their moves at the same time, one thread each, a move staying in its cell (one that would leave it is refused, a
# symmetric proposal), and the board shifted by a random offset every sweep. Two spheres moving at the same time are
# then never within reach of each other. The overlap test reads the members of the sphere's own cell (moved only by
# this thread) and the one or two cell grids of generate._mc_setup for every other sphere, sorted again before every
# colour. A cell's moves draw from the seed, the sweep, the colour and the cell (xorshift64*), so a sweep does not
# depend on the order the threads run in: it is the cells taken one after the other (_mc_board_ref, the self-check's
# reference). The moves are those of generate._mc_sweeps (uniform in a cube of +-disp, accepted where nothing
# overlaps); their order differs from the CPU's blocks, so a packing is another (equivalent) sample.
MC_GPU_MIN = 30000          # spheres, at least, for the GPU moves (below, the launches of a sweep cost more)
_MF = {}
_M64 = 0xFFFFFFFFFFFFFFFF


def _mix64_py(z):
    z &= _M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return z ^ (z >> 31)


def _board(L, Lz, Wt, rmax):
    """Cells of the board along x, y, z (even, at least 4; 1 through a film) and their sides; None when the box is
    too small for a board."""
    nb = np.ones(3, np.int64)
    for a, ext in enumerate((L, L, Lz)):
        if a == 2 and Wt > 0.0:
            continue
        k = int(ext / (2.0 * rmax) * (1.0 - 1e-9))
        k -= k % 2
        if k < 4:
            return None
        nb[a] = k
    return nb, np.array([L / nb[0], L / nb[1], Lz / nb[2]])


def _sweep_draws(seed, n_sweeps, nb, B):
    """Per sweep the board's shift (as generate.mc_sweeps draws it) and the seed of every colour."""
    rng = np.random.default_rng(seed)
    base = _mix64_py(seed & 0xFFFFFFFFFFFF)
    sh = np.zeros((n_sweeps, 3))
    sd = np.zeros((n_sweeps, 8), np.uint64)
    for s in range(n_sweeps):
        sh[s] = np.where(nb > 1, rng.random(3) * B, 0.0)
        for c in range(8):
            sd[s, c] = np.uint64(_mix64_py(base ^ (((s * 8 + c) * 0x632BE59BD9B4E019) & _M64)))
    return sh, sd


def _groups(r, L, Lz):
    """The cell grids of generate._mc_setup for radii r: (grp, rg, nc, ncz, cs, csz, off, ng)."""
    n = len(r)
    rmax = float(r.max())
    small = r * 2.5 < rmax
    r_s = float(r[small].max()) if small.any() else 0.0
    ng = 2 if r_s > 0.0 else 1
    if ng == 1:
        r_s = rmax
    grp = (r > r_s).astype(np.int32)
    rg = np.array([r_s, rmax])
    nc = np.zeros(2, np.int64)
    ncz = np.zeros(2, np.int64)
    cs = np.zeros(2)
    csz = np.zeros(2)
    off = np.zeros(3, np.int64)
    for g in range(ng):
        c0 = 2.0 * rg[g]
        if g == 0 and ng == 2:
            c0 = max(c0, (L * L * Lz / (8.0 * n)) ** (1.0 / 3.0))
        nc[g] = max(int(L / c0), 3)
        cs[g] = L / nc[g]
        ncz[g] = max(int(Lz / c0), 3)
        csz[g] = Lz / ncz[g]
        off[g + 1] = off[g] + nc[g] * nc[g] * ncz[g]
    while off[ng] > 60_000_000:
        # a cell grid of very small spheres in a very large box: coarser cells (the test is the same)
        for g in range(ng):
            nc[g], ncz[g] = max(3, (nc[g] * 7) // 8), max(3, (ncz[g] * 7) // 8)
            cs[g], csz[g] = L / nc[g], Lz / ncz[g]
            off[g + 1] = off[g] + nc[g] * nc[g] * ncz[g]
    return grp, rg, nc, ncz, cs, csz, off, ng


class _McFields:
    """Fields and kernels of the board moves for up to nc spheres, bc board cells and gc grid cells."""

    def __init__(self, nc, bc, gc):
        import taichi as ti
        f64, i32, u64 = ti.f64, ti.i32, ti.u64
        self.caps = (nc, bc, gc)
        fb = ti.FieldsBuilder()

        def fld(dt, shape):
            f = ti.field(dt)
            fb.dense(ti.ij if isinstance(shape, tuple) else ti.i, shape).place(f)
            return f
        x = fld(f64, (nc, 3))
        r = fld(f64, nc)
        grp = fld(i32, nc)
        bid = fld(i32, nc)
        gid = fld(i32, nc)
        bcount = fld(i32, bc)
        bstart = fld(i32, bc + 1)
        bfill = fld(i32, bc)
        border = fld(i32, nc)
        gcount = fld(i32, gc)
        gstart = fld(i32, gc + 1)
        gfill = fld(i32, gc)
        gorder = fld(i32, nc)
        part_i = fld(i32, max(bc, gc, nc) // CHUNK + 2)
        acc = fld(ti.i64, 2)
        low = fld(f64, 2)
        gp = fld(f64, 32)
        gi = fld(i32, 32)
        self.tree = fb.finalize()
        self.f = dict(x=x, r=r, grp=grp, gp=gp, gi=gi)
        GOLD = 0x9E3779B97F4A7C15

        @ti.func
        def scan_into(cnt: ti.template(), out: ti.template(), nitem, part: ti.template()):
            nch = (nitem + CHUNK - 1) // CHUNK
            for cc_ in range(nch):
                lo = cc_ * CHUNK
                hi = ti.min(nitem, lo + CHUNK)
                a_ = 0
                for k in range(lo, hi):
                    a_ += cnt[k]
                part[cc_] = a_
            ti.loop_config(serialize=True)
            for cc_ in range(1):
                a_ = 0
                for q in range(nch):
                    w = part[q]
                    part[q] = a_
                    a_ += w
                out[nitem] = a_
            for cc_ in range(nch):
                lo = cc_ * CHUNK
                hi = ti.min(nitem, lo + CHUNK)
                a_ = part[cc_]
                for k in range(lo, hi):
                    out[k] = a_
                    a_ += cnt[k]

        @ti.func
        def mix64(z):
            z = (z ^ (z >> ti.u64(30))) * ti.u64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> ti.u64(27))) * ti.u64(0x94D049BB133111EB)
            return z ^ (z >> ti.u64(31))

        @ti.func
        def block_of(px, py, pz):
            # gp: 0 L, 1 Lz, 2 Wt, 3 disp, 4-6 shift, 7-9 cell sides; gi: 1-3 cells along x, y, z
            bx = int(((px - gp[4]) % gp[0]) / gp[7])
            by = int(((py - gp[5]) % gp[0]) / gp[8])
            bz = int(((pz - gp[6]) % gp[1]) / gp[9])
            if bx >= gi[1]:
                bx = gi[1] - 1
            if by >= gi[2]:
                by = gi[2] - 1
            if bz >= gi[3]:
                bz = gi[3] - 1
            return (bx * gi[2] + by) * gi[3] + bz

        @ti.func
        def grid_cell(px, py, pz, g):
            # gi: 4 + 2 g cells along x/y, 5 + 2 g along z, 8 offset of grid 1; gp: 10 + 2 g, 11 + 2 g cell sides
            nc_ = gi[4 + 2 * g]
            ncz = gi[5 + 2 * g]
            cx = int(px / gp[10 + 2 * g]) % nc_
            cy = int(py / gp[10 + 2 * g]) % nc_
            cz = int(pz / gp[11 + 2 * g]) % ncz
            o = 0
            if g == 1:
                o = gi[8]
            return o + (cx * nc_ + cy) * ncz + cz

        @ti.func
        def apart2(j, px, py, pz):
            # squared periodic distance of sphere j from (px, py, pz), the wrap of generate._mc_overlaps
            L = gp[0]
            Lz = gp[1]
            dx = x[j, 0] - px
            dy = x[j, 1] - py
            dz = x[j, 2] - pz
            if dx > 0.5 * L:
                dx -= L
            elif dx < -0.5 * L:
                dx += L
            if dy > 0.5 * L:
                dy -= L
            elif dy < -0.5 * L:
                dy += L
            if dz > 0.5 * Lz:
                dz -= Lz
            elif dz < -0.5 * Lz:
                dz += Lz
            return dx * dx + dy * dy + dz * dz

        @ti.func
        def scan_grids(i, px, py, pz, ri, b, mode, full):
            """mode 0: whether sphere i at p overlaps a sphere outside board cell b (1 / 0); mode 1: the smallest
            centre distance over full-size contact distance of i's pairs closer than it (full: the radii scale)."""
            res = 0.0
            if mode == 1:
                res = 1e300
            for g in range(gi[9]):
                nc_ = gi[4 + 2 * g]
                ncz = gi[5 + 2 * g]
                cs = gp[10 + 2 * g]
                csz = gp[11 + 2 * g]
                o = 0
                if g == 1:
                    o = gi[8]
                reach_r = ri + gp[14 + g]
                if mode == 1:
                    reach_r = (ri + gp[14 + g]) * full
                cx = int(px / cs) % nc_
                cy = int(py / cs) % nc_
                cz = int(pz / csz) % ncz
                reach = int(ti.ceil(reach_r / cs))
                reachz = int(ti.ceil(reach_r / csz))
                lx = -reach
                hx = reach
                bx = cx
                by = cy
                lz = -reachz
                hz = reachz
                bz = cz
                if 2 * reach + 1 >= nc_:
                    lx = 0
                    hx = nc_ - 1
                    bx = 0
                    by = 0
                if 2 * reachz + 1 >= ncz:
                    lz = 0
                    hz = ncz - 1
                    bz = 0
                for ox in range(lx, hx + 1):
                    ax = (bx + ox) % nc_
                    for oy in range(lx, hx + 1):
                        ay = (by + oy) % nc_
                        for oz in range(lz, hz + 1):
                            az = (bz + oz) % ncz
                            c = o + (ax * nc_ + ay) * ncz + az
                            for e in range(gstart[c], gstart[c] + gcount[c]):
                                j = gorder[e]
                                if mode == 0:
                                    if res == 0.0 and bid[j] != b:
                                        sr = ri + r[j]
                                        if apart2(j, px, py, pz) < sr * sr:
                                            res = 1.0
                                else:
                                    if j != i:
                                        sr = (ri + r[j]) * full
                                        d2 = apart2(j, px, py, pz)
                                        if d2 < (sr * (1.0 + 1e-9)) ** 2:
                                            res = ti.min(res, ti.sqrt(d2) / (ri + r[j]))
                if mode == 0 and res > 0.0:
                    break
            return res

        @ti.kernel
        def set_sweep(sx: f64, sy: f64, sz: f64, disp: f64):
            for q in range(1):
                gp[4] = sx
                gp[5] = sy
                gp[6] = sz
                gp[3] = disp
                acc[0] = 0
                acc[1] = 0

        @ti.kernel
        def bin_board():
            n = gi[0]
            nb = gi[10]
            for c in range(nb):
                bcount[c] = 0
                bfill[c] = 0
            for i in range(n):
                b = block_of(x[i, 0], x[i, 1], x[i, 2])
                bid[i] = b
                ti.atomic_add(bcount[b], 1)
            scan_into(bcount, bstart, nb, part_i)
            for i in range(n):
                b = bid[i]
                k = ti.atomic_add(bfill[b], 1)
                border[bstart[b] + k] = i
            for c in range(nb):
                # the members of a cell in ascending number (the reference's stable sort)
                lo = bstart[c]
                for p in range(1, bcount[c]):
                    w = border[lo + p]
                    q = p - 1
                    while q >= 0:
                        if border[lo + q] <= w:
                            break
                        border[lo + q + 1] = border[lo + q]
                        q -= 1
                    border[lo + q + 1] = w

        @ti.kernel
        def bin_grid():
            n = gi[0]
            ncg = gi[11]
            for c in range(ncg):
                gcount[c] = 0
                gfill[c] = 0
            for i in range(n):
                c = grid_cell(x[i, 0], x[i, 1], x[i, 2], grp[i])
                gid[i] = c
                ti.atomic_add(gcount[c], 1)
            scan_into(gcount, gstart, ncg, part_i)
            for i in range(n):
                c = gid[i]
                k = ti.atomic_add(gfill[c], 1)
                gorder[gstart[c] + k] = i

        @ti.kernel
        def colour_pass(colour: i32, seed: u64):
            nb = gi[10]
            L = gp[0]
            Lz = gp[1]
            Wt = gp[2]
            disp = gp[3]
            nyz = gi[2] * gi[3]
            for b in range(nb):
                bx = b // nyz
                by = (b // gi[3]) % gi[2]
                bz = b % gi[3]
                if (bx % 2) * 4 + (by % 2) * 2 + (bz % 2) == colour:
                    lo = bstart[b]
                    m = bstart[b + 1] - lo
                    st = mix64(seed ^ (ti.cast(b, u64) * ti.u64(GOLD))) | ti.u64(1)
                    a_ = 0
                    for t in range(m):
                        u = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0])
                        for q in ti.static(range(5)):
                            st ^= st >> ti.u64(12)
                            st ^= st << ti.u64(25)
                            st ^= st >> ti.u64(27)
                            u[q] = ti.cast((st * ti.u64(0x2545F4914F6CDD1D)) >> ti.u64(11), f64) * (1.0 / 9007199254740992.0)
                        i = border[lo + int(u[0] * m)]
                        px = (x[i, 0] + (u[1] - 0.5) * 2.0 * disp) % L
                        py = (x[i, 1] + (u[2] - 0.5) * 2.0 * disp) % L
                        pz = x[i, 2] + (u[3] - 0.5) * 2.0 * disp
                        ok = 1
                        if Wt > 0.0:
                            if pz - r[i] < 0.0 or pz + r[i] > Wt:
                                ok = 0
                        else:
                            pz = pz % Lz
                        if ok == 1 and block_of(px, py, pz) != b:
                            ok = 0
                        if ok == 1:
                            # the cell's own members, where they are now
                            for e in range(lo, lo + m):
                                j = border[e]
                                if j != i and ok == 1:
                                    sr = r[i] + r[j]
                                    if apart2(j, px, py, pz) < sr * sr:
                                        ok = 0
                        if ok == 1:
                            if scan_grids(i, px, py, pz, r[i], b, 0, 1.0) > 0.0:
                                ok = 0
                        if ok == 1:
                            x[i, 0] = px
                            x[i, 1] = py
                            x[i, 2] = pz
                            a_ += 1
                    ti.atomic_add(acc[0], a_)
                    ti.atomic_add(acc[1], m)

        @ti.kernel
        def take_acc() -> ti.types.vector(2, ti.i64):
            return ti.Vector([acc[0], acc[1]])

        @ti.kernel
        def contact_ratio(full: f64) -> ti.types.vector(2, f64):
            """(the smallest centre distance over the radii sum among pairs closer than full x that sum, the
            smallest wall distance over the radius in a film); 1e300 where there is none."""
            n = gi[0]
            Wt = gp[2]
            low[0] = 1e300
            low[1] = 1e300
            for i in range(n):
                ti.atomic_min(low[0], scan_grids(i, x[i, 0], x[i, 1], x[i, 2], r[i], -1, 1, full))
                if Wt > 0.0:
                    ti.atomic_min(low[1], ti.min(x[i, 2], Wt - x[i, 2]) / r[i])
            return ti.Vector([low[0], low[1]])

        self.set_sweep = set_sweep
        self.bin_board = bin_board
        self.bin_grid = bin_grid
        self.colour_pass = colour_pass
        self.take_acc = take_acc
        self.contact_ratio = contact_ratio
        self.prog = _prog()

    def fits(self, *need):
        return all(a >= b for a, b in zip(self.caps, need))

    def destroy(self):
        try:
            self.tree.destroy()
        except Exception:                                      # noqa: BLE001
            pass


def _mc_fields(n, nboard, ngrid):
    need = (_cap(n, 4096), _cap(nboard, 4096), _cap(ngrid, 4096))
    cur = _MF.get("obj")
    if cur is not None and cur.prog == _prog() and cur.fits(*need):
        return cur
    if cur is not None and cur.prog == _prog():
        cur.destroy()
        need = tuple(max(a, b) for a, b in zip(need, cur.caps))
    _MF["obj"] = _McFields(*need)
    return _MF["obj"]


class McEngine:
    """generate.mc_sweeps (uniform dispersion, no jumps) on the Taichi backend, the spheres kept on the device
    between calls (mc_compress alternates sweeps and the inflation to the first contact)."""

    def __init__(self, L, Lz, Wt):
        self.L, self.Lz, self.Wt = float(L), float(Lz), float(Wt)
        self.F = None
        self.n = 0
        self.sweeps_done = 0
        self.seconds = 0.0

    def load(self, pos, r):
        """The spheres (positions wrapped into the box) and their radii now. False when the box holds no board."""
        r = np.ascontiguousarray(r, np.float64)
        self.n = n = len(r)
        bd = _board(self.L, self.Lz, self.Wt, float(r.max()))
        if bd is None:
            return False
        self.nb, self.B = bd
        x = np.array(pos, np.float64)
        x[:, :2] = np.mod(x[:, :2], self.L)
        if self.Wt <= 0.0:
            x[:, 2] = np.mod(x[:, 2], self.Lz)
        grp, rg, nc, ncz, cs, csz, off, ng = _groups(r, self.L, self.Lz)
        self.F = _mc_fields(n, int(np.prod(self.nb)), int(off[ng]))
        self._x = x
        self._r = r
        self._grids(r)
        _put(self.F.f["x"], x, n)
        return True

    def _grids(self, r):
        grp, rg, nc, ncz, cs, csz, off, ng = _groups(r, self.L, self.Lz)
        need = (self.n, int(np.prod(self.nb)), int(off[ng]))
        if not self.F.fits(*(_cap(v, 4096) for v in need)):
            x_now = self.F.f["x"].to_numpy()[:self.n] if self.sweeps_done else self._x
            self.F = _mc_fields(*need)
            _put(self.F.f["x"], x_now, self.n)
        gp = np.zeros(32)
        gi = np.zeros(32, np.int64)
        gp[:3] = [self.L, self.Lz, self.Wt]
        gp[7:10] = self.B
        gi[0] = self.n
        gi[1:4] = self.nb
        for g in range(2):
            gi[4 + 2 * g], gi[5 + 2 * g] = nc[g], ncz[g]
            gp[10 + 2 * g], gp[11 + 2 * g] = cs[g], csz[g]
            gp[14 + g] = rg[g]
        gi[8] = off[1]
        gi[9] = ng
        gi[10] = int(np.prod(self.nb))
        gi[11] = off[ng]
        _put(self.F.f["gp"], gp, 32)
        _put(self.F.f["gi"], gi, 32)
        _put(self.F.f["r"], r, self.n)
        _put(self.F.f["grp"], grp, self.n)

    def set_radii(self, r):
        """New radii (the sizes of a compression round); the board stays as wide as the first radii need."""
        r = np.ascontiguousarray(r, np.float64)
        if float(r.max()) * 2.0 > float(self.B[:2].min()) * (1.0 - 1e-9) or (self.Wt <= 0.0 and
                                                                             float(r.max()) * 2.0 > float(self.B[2])):
            bd = _board(self.L, self.Lz, self.Wt, float(r.max()))
            if bd is None:
                return False
            self.nb, self.B = bd
        self._r = r
        self._grids(r)
        return True

    def sweeps(self, n_sweeps, disp0, seed):
        """n_sweeps sweeps of local moves, the step adapted as generate._mc_sweeps adapts it (towards 30-40 %
        acceptance in the first half); returns the acceptance."""
        t0 = time.time()
        F = self.F
        sh, sd = _sweep_draws(int(seed), n_sweeps, self.nb, self.B)
        cols = [c for c in range(8) if ((c & 4) == 0 or self.nb[0] > 1) and ((c & 2) == 0 or self.nb[1] > 1)
                and ((c & 1) == 0 or self.nb[2] > 1)]
        disp = float(disp0)
        acc_total = loc_total = 0
        for s in range(n_sweeps):
            F.set_sweep(float(sh[s, 0]), float(sh[s, 1]), float(sh[s, 2]), disp)
            F.bin_board()
            for c in cols:
                F.bin_grid()
                F.colour_pass(c, int(sd[s, c]))
            a = F.take_acc()
            acc, loc = int(a[0]), int(a[1])
            acc_total += acc
            loc_total += loc
            if s < n_sweeps // 2 and s % 20 == 19:
                rate = acc / max(loc, 1)
                if rate > 0.40:
                    disp *= 1.08
                elif rate < 0.30:
                    disp *= 0.93
                disp = min(disp, 0.25 * self.L)
                disp = max(disp, 1e-6 * self.L)
        self.sweeps_done += n_sweeps
        self.seconds += time.time() - t0
        return acc_total / max(1, loc_total)

    def ratio(self, scale):
        """generate.mc_compress's inflation to the first contact at the radii now (scale of the full size):
        the factor the radii may grow by."""
        F = self.F
        F.bin_grid()
        lo = F.contact_ratio(1.0 / float(scale))
        ratio = 1.0 / float(scale) if float(lo[0]) >= 1e299 else float(lo[0])
        if self.Wt > 0.0:
            ratio = min(ratio, float(lo[1]))
        return ratio

    def read(self):
        return self.F.f["x"].to_numpy()[:self.n].copy()


def mc_engine_for(n, L, Lz, Wt, log=None):
    """An McEngine when the Monte-Carlo moves of n spheres go to the GPU (or the Taichi CPU kernels, asked for)."""
    mode = _mode()
    if mode == "off" or (mode == "auto" and n < MC_GPU_MIN):
        return None
    arch = _arch(log)
    if arch is None:
        return None
    if arch == "cuda" and not self_check(log):
        return None
    eng = McEngine(L, Lz, Wt)
    eng.arch = arch
    said = f"Monte-Carlo moves on {'the NVIDIA GPU (CUDA)' if arch == 'cuda' else 'the CPU (Taichi kernels)'}"
    if log is not None and _STATE.get("said_mc") != said:
        log("    " + said)
        _STATE["said_mc"] = said
    return eng


def _mc_board_ref(x, r, L, Lz, Wt, disp, sh, sd, nb, B):
    """The board sweeps one cell after the other (the self-check's reference): the same draws and tests as the
    kernels, every other sphere tested directly."""
    return _ref_kernel()(x, r, float(L), float(Lz), float(Wt), float(disp), sh, sd, np.asarray(nb, np.int64),
                         np.asarray(B, np.float64))


_REF = {}


def _ref_kernel():
    if "k" in _REF:
        return _REF["k"]
    from numba import njit
    from . import generate as GEN
    mix64, urand = GEN._mix64, GEN._urand

    @njit(cache=False)
    def block_of(px, py, pz, sh, B, nb, L, Lz):
        bx = int(((px - sh[0]) % L) / B[0])
        by = int(((py - sh[1]) % L) / B[1])
        bz = int(((pz - sh[2]) % Lz) / B[2])
        if bx >= nb[0]:
            bx = nb[0] - 1
        if by >= nb[1]:
            by = nb[1] - 1
        if bz >= nb[2]:
            bz = nb[2] - 1
        return (bx * nb[1] + by) * nb[2] + bz

    @njit(cache=False)
    def run(x, r, L, Lz, Wt, disp, sh, sd, nb, B):
        n = x.shape[0]
        nbt = nb[0] * nb[1] * nb[2]
        acc = 0
        tried = 0
        bid = np.empty(n, np.int64)
        st = np.empty(1, np.uint64)
        for s in range(sh.shape[0]):
            shs = sh[s]
            for i in range(n):
                bid[i] = block_of(x[i, 0], x[i, 1], x[i, 2], shs, B, nb, L, Lz)
            order = np.argsort(bid, kind="mergesort")
            start = np.zeros(nbt + 1, np.int64)
            for i in range(n):
                start[bid[i] + 1] += 1
            for b in range(nbt):
                start[b + 1] += start[b]
            for c in range(8):
                for b in range(nbt):
                    bx = b // (nb[1] * nb[2])
                    by = (b // nb[2]) % nb[1]
                    bz = b % nb[2]
                    if (bx % 2) * 4 + (by % 2) * 2 + (bz % 2) != c:
                        continue
                    lo = start[b]
                    m = start[b + 1] - lo
                    st[0] = mix64(sd[s, c] ^ (np.uint64(b) * np.uint64(0x9E3779B97F4A7C15))) | np.uint64(1)
                    for t in range(m):
                        u0 = urand(st)
                        u1 = urand(st)
                        u2 = urand(st)
                        u3 = urand(st)
                        urand(st)
                        i = order[lo + int(u0 * m)]
                        px = (x[i, 0] + (u1 - 0.5) * 2.0 * disp) % L
                        py = (x[i, 1] + (u2 - 0.5) * 2.0 * disp) % L
                        pz = x[i, 2] + (u3 - 0.5) * 2.0 * disp
                        tried += 1
                        if Wt > 0.0:
                            if pz - r[i] < 0.0 or pz + r[i] > Wt:
                                continue
                        else:
                            pz = pz % Lz
                        if block_of(px, py, pz, shs, B, nb, L, Lz) != b:
                            continue
                        hit = False
                        for j in range(n):
                            if j == i:
                                continue
                            dx = x[j, 0] - px
                            dy = x[j, 1] - py
                            dz = x[j, 2] - pz
                            if dx > 0.5 * L:
                                dx -= L
                            elif dx < -0.5 * L:
                                dx += L
                            if dy > 0.5 * L:
                                dy -= L
                            elif dy < -0.5 * L:
                                dy += L
                            if dz > 0.5 * Lz:
                                dz -= Lz
                            elif dz < -0.5 * Lz:
                                dz += Lz
                            sr = r[i] + r[j]
                            if dx * dx + dy * dy + dz * dz < sr * sr:
                                hit = True
                                break
                        if hit:
                            continue
                        x[i, 0] = px
                        x[i, 1] = py
                        x[i, 2] = pz
                        acc += 1
        return acc, tried
    _REF["k"] = run
    return run


def _check_mc(GEN, kind, rng):
    """Three sweeps of board moves of spheres of two sizes (0.46 and 0.15, so two cell grids) on a jittered lattice
    - per unit cell one large sphere and four small ones, 49 vol%, five spheres a board cell - in a box or a film:
    the kernels against the cells taken one after the other; then the inflation to the first contact at 0.9 of the
    size against mc_compress's pair search. Returns the largest difference relative to the smaller radius."""
    k = 12
    L = float(k)
    g = np.stack(np.meshgrid(np.arange(k), np.arange(k), np.arange(k), indexing="ij"), -1).reshape(-1, 3).astype(float)
    big = g + 0.5
    small = [g, g + [0.5, 0.0, 0.0], g + [0.0, 0.5, 0.0], g + [0.0, 0.0, 0.5]]
    x = np.concatenate([big] + small)
    r = np.concatenate([np.full(len(big), 0.46)] + [np.full(len(g), 0.15)] * 4)
    x = x + rng.uniform(-0.02, 0.02, x.shape)
    if kind == "film":
        Wt, Lz = L, L + 2.0
        keep = (x[:, 2] - r > 0.0) & (x[:, 2] + r < Wt)
        x, r = x[keep], r[keep]
    else:
        Wt, Lz = 0.0, L
        x[:, 2] = np.mod(x[:, 2], Lz)
    x[:, :2] = np.mod(x[:, :2], L)
    order = rng.permutation(len(r))                      # numbers not in the lattice's order
    x, r = np.ascontiguousarray(x[order]), np.ascontiguousarray(r[order])
    eng = McEngine(L, Lz, Wt)
    if not eng.load(x, r):
        raise RuntimeError("the check's box holds no board")
    disp = 0.08
    sh, sd = _sweep_draws(12345, 3, eng.nb, eng.B)
    F = eng.F
    for s in range(3):
        F.set_sweep(float(sh[s, 0]), float(sh[s, 1]), float(sh[s, 2]), disp)
        F.bin_board()
        for c in range(8):
            if (c & 1) and eng.nb[2] == 1:
                continue
            F.bin_grid()
            F.colour_pass(c, int(sd[s, c]))
    x_gpu = eng.read()
    x_ref = np.ascontiguousarray(x.copy())
    acc, tried = _mc_board_ref(x_ref, r, L, Lz, Wt, disp, sh, sd, eng.nb, eng.B)
    if not 0.05 < acc / max(tried, 1) < 0.95:
        raise RuntimeError(f"the check's moves were accepted {acc} of {tried} times")
    d = x_gpu - x_ref
    d[:, :2] -= L * np.round(d[:, :2] / L)
    if Wt <= 0.0:
        d[:, 2] -= Lz * np.round(d[:, 2] / Lz)
    err = float(np.max(np.abs(d)) / float(r.min()))
    # the inflation to the first contact, the radii now taken as 0.95 of the full size (pairs within 5 % of
    # contact limit it); a ratio beyond 1 / 0.95 does not count (mc_compress caps the size at full)
    eng.set_radii(r)
    q = min(eng.ratio(0.95), 1.0 / 0.95)
    ci, cj, cd = GEN._sphere_pairs(x_gpu, r / 0.95, np.array([L, L, Lz]), factor=1.0 + 1e-9)
    want = 1.0 / 0.95 if cd.size == 0 else float(np.min(cd / (r[ci] + r[cj])))
    if Wt > 0.0:
        want = min(want, float(np.min(np.minimum(x_gpu[:, 2], Wt - x_gpu[:, 2]) / r)))
    want = min(want, 1.0 / 0.95)
    if not want < 1.0 / 0.95 - 1e-6:
        raise RuntimeError("the check's packing has no pair within 5 % of contact")
    return max(err, abs(q - want) / want)
