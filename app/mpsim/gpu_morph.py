"""The distance transform, the local thickness and the structure tensor of a voxel phase on an NVIDIA GPU (5.18.0).

The grain analysis of a run (grains.py) measures the local thickness of the matrix (thickness.radii) and, for
particles of aspect ratio 2 and more, the orientation tensor from the image (orientation.structure_tensor_axes). On the
CPU they took most of the analysis after the packing: 139 s of a 688^3 polyhedra run on a 4090 PC, beside the solves,
of which the structure tensor took 62 % and the local thickness 26 % (5.17.4). The kernels below are the same steps,
written for Taichi, which compiles them for an NVIDIA GPU (CUDA) or for the CPU:

* the squared periodic distance to the nearest seed (thickness._spread): along z by a sweep up and a sweep down
  of every line, then along y and x the minimum over |d| <= R of the squared distance at the neighbour d away plus
  d^2 - in integers, so the GPU's distances and radii are the CPU's exactly, bit for bit;
* the local thickness (thickness.radii): 25 radii from the largest inscribed sphere down to one voxel, each a
  spread of the centres and a take of the voxels nearer than r;
* the structure tensor (orientation.py, PuMA's definition): the Gaussian derivatives of the distance (sigma 0.7),
  the products of the gradient smoothed over rho 1.4 - separable correlations with scipy's own kernel weights,
  periodic as the box - and per voxel of the phase the eigenvector of the smallest eigenvalue by cyclic Jacobi
  rotations, in double precision (numpy's eigh and the rotations agree to 4e-13 on a platelet packing). The box is
  taken in slabs along x with a margin of 9 voxels, as the CPU takes it in blocks, so that the memory stays small.

Before the first use in a process the GPU's answers are compared with the CPU's on a small cell (self_check): the
distances and radii must be equal, the tensor within 1e-10; a failure leaves the CPU solvers for the process. The
memory taken on the card is reserved in the GPU ledger the solves use (amr_fv._GpuSlot); an analysis that does not fit
the memory free runs on the CPU. Where a box meant for the GPU ran on the CPU, the notes of the analysis say why
(take_notes, the log line of grains.py). The Taichi program is given back after the analysis when this module started it.

MPSIM_MORPH_GPU: "auto" (the GPU when one answers), "off" (the CPU), "cpu" (these kernels on the CPU - the self-test
on a computer without a GPU).
"""
# (no "from __future__ import annotations": Taichi reads the kernels' type annotations as objects)
import math
import os
import time

import numpy as np

FAR = 1 << 29                   # thickness.FAR
# a smaller box stays on the CPU: Taichi's start, the check and the kernels take about 9 s in a run, the CPU (18
# threads) 0.6 s at 96^3, 2.4 s at 192^3, 9 s at 256^3, 17 s at 320^3
GPU_MIN_VOX = 300 ** 3
SLAB_BYTES = 2.0e9              # the structure tensor's slab buffers, at most
CHECK_TOL = 1e-10

_STATE = {"checked": None, "why": "", "kern": None, "started": False, "busy": False, "notes": [],
          "log": None}


def _mode():
    m = (os.environ.get("MPSIM_MORPH_GPU") or "auto").strip().lower()
    return m if m in ("auto", "off", "cpu") else "auto"


def wanted(nvox):
    """Whether a box of nvox voxels goes to these kernels here (without starting anything that is not needed)."""
    mode = _mode()
    if mode == "off" or _STATE["busy"]:                    # busy: the check's CPU answers
        return False
    if mode != "cpu":
        if nvox < GPU_MIN_VOX:
            return False
        from .solvers import suspension as SU
        if SU.cuda_device_count() <= 0:
            return False
    if _STATE["checked"] is False:
        if "memory" not in _STATE["why"].lower():
            _fell(_STATE["why"])
            return False
        _STATE["checked"] = None                           # the card was full at that moment: checked again
    return True


def begin(log=None):
    """The start of an analysis: forgets the notes of earlier ones; log takes the line of a wait for the GPU."""
    _STATE["notes"], _STATE["log"] = [], log


def take_notes():
    """The notes since begin() (and forget them), for the log: what ran on these kernels, and why a part meant for the
    GPU ran on the CPU."""
    out, _STATE["notes"], _STATE["log"] = _STATE["notes"], [], None
    return out


def _fell(why, what=""):
    t = f"{what + ' ' if what else ''}on the CPU, not on the GPU: {why or 'unknown'}"
    if t not in _STATE["notes"]:
        _STATE["notes"].append(t)


def _ran(what, t0):
    _STATE["notes"].append(f"{what} {'with the Taichi kernels on the CPU' if _mode() == 'cpu' else 'on the GPU'} "
                           f"({time.time() - t0:.1f} s)")


def _start():
    """Taichi on CUDA (or on the CPU when asked); the kernels compiled once per process. None when it cannot start."""
    from .solvers import suspension as SU
    was = SU._TI.get("arch")
    try:
        got = SU.init_backend("cpu" if _mode() == "cpu" else "auto", None)
    except Exception as e:                                             # noqa: BLE001
        _STATE["why"] = f"Taichi did not start: {e}"
        return None
    if _mode() != "cpu" and got != "cuda":
        _STATE["why"] = "no NVIDIA GPU with CUDA found"
        return None
    if was is None:
        _STATE["started"] = True
    if _STATE["kern"] is None or _STATE["kern"]["prog"] != _prog():
        _STATE["kern"] = _kernels()
    return got


def _prog():
    """Which Taichi program runs (suspension.init_backend counts them). Its address will not do: a program started
    after another ended can lie at the same one, and kernels kept from the ended one would run on it."""
    from .solvers import suspension as SU
    return SU._TI.get("starts", 0)


def _finish():
    """Gives the Taichi program back when this module started it (its CUDA memory pool stays on the card otherwise)."""
    if _STATE["started"]:
        from . import gpu_pack as GP
        from .solvers import suspension as SU
        try:
            if SU._TI.get("arch") == "cuda":
                GP.release()
            else:
                SU.release()
        except Exception:                                              # noqa: BLE001
            pass
        _STATE["started"] = False
        _STATE["kern"] = None


def _kernels():
    import taichi as ti
    from .orientation import TIE
    nd3i = ti.types.ndarray(dtype=ti.i32, ndim=3)
    nd3f = ti.types.ndarray(dtype=ti.f64, ndim=3)
    nd3u = ti.types.ndarray(dtype=ti.u8, ndim=3)
    nd1f = ti.types.ndarray(dtype=ti.f64, ndim=1)

    @ti.func
    def seed_of(src: ti.template(), i, j, k, lim, above):
        v = ti.cast(src[i, j, k], ti.i32)
        s = 0
        if above != 0:
            s = 1 if v >= lim else 0
        else:
            s = 1 if v == 0 else 0
        return s

    @ti.kernel
    def line(src: ti.types.ndarray(ndim=3), lim: ti.i32, above: ti.i32, R: ti.i32, out: nd3i):
        """thickness._line along z of every (i, j): the squared periodic distance to the nearest seed, FAR beyond R."""
        n0, n1, n2 = out.shape[0], out.shape[1], out.shape[2]
        for i, j in ti.ndrange(n0, n1):
            d = n2 + R + 1
            for k in range(ti.max(n2 - R - 1, 0), n2):
                d = 0 if seed_of(src, i, j, k, lim, above) != 0 else d + 1
            for k in range(n2):
                d = 0 if seed_of(src, i, j, k, lim, above) != 0 else d + 1
                out[i, j, k] = d
            d = n2 + R + 1
            top = ti.min(R + 1, n2) - 1
            for t in range(top + 1):
                k = top - t
                d = 0 if seed_of(src, i, j, k, lim, above) != 0 else d + 1
            for t in range(n2):
                k = n2 - 1 - t
                d = 0 if seed_of(src, i, j, k, lim, above) != 0 else d + 1
                m = ti.min(d, out[i, j, k])
                out[i, j, k] = m * m if m <= R else FAR

    @ti.kernel
    def window(T: nd3i, S: nd3i, R: ti.i32, axis: ti.i32):
        """thickness._window along axis (0 or 1): S = min over |d| <= min(R, n // 2) of T at d away + d^2."""
        n0, n1, n2 = T.shape[0], T.shape[1], T.shape[2]
        n = n0 if axis == 0 else n1
        h = ti.min(R, n // 2)
        for i, j, k in ti.ndrange(n0, n1, n2):
            best = T[i, j, k]
            for d in range(1, h + 1):
                dd = d * d
                a = 0
                b = 0
                if axis == 0:
                    a = T[(i + d) % n0, j, k]
                    b = T[(i - d + n0) % n0, j, k]
                else:
                    a = T[i, (j + d) % n1, k]
                    b = T[i, (j - d + n1) % n1, k]
                best = ti.min(best, a + dd, b + dd)
            S[i, j, k] = best

    top_f = ti.field(ti.i32, shape=())

    @ti.kernel
    def top(a: nd3i):
        top_f[None] = 0
        for i, j, k in ti.ndrange(a.shape[0], a.shape[1], a.shape[2]):
            ti.atomic_max(top_f[None], a[i, j, k])

    @ti.kernel
    def take(near: nd3i, r2: ti.f64, code: nd3u, c: ti.i32):
        for i, j, k in ti.ndrange(near.shape[0], near.shape[1], near.shape[2]):
            if code[i, j, k] == 0 and ti.cast(near[i, j, k], ti.f64) < r2:
                code[i, j, k] = ti.cast(c, ti.u8)

    # ---- the structure tensor
    @ti.kernel
    def sqrt_slab(D2: nd3i, x0: ti.i32, m: ti.i32, d: nd3f):
        n0 = D2.shape[0]
        for s, j, k in ti.ndrange(d.shape[0], d.shape[1], d.shape[2]):
            x = (x0 - m + s) % n0
            x = x + n0 if x < 0 else x
            d[s, j, k] = ti.sqrt(ti.cast(D2[x, j, k], ti.f64))

    @ti.kernel
    def corr0(src: nd3f, dst: nd3f, w: nd1f, r: ti.i32, off: ti.i32):
        """dst[s] = sum_t w[t] src[s + off + t - r] along x, the slab's ends held (scipy's mode "nearest")."""
        ns = src.shape[0]
        for s, j, k in ti.ndrange(dst.shape[0], dst.shape[1], dst.shape[2]):
            acc = 0.0
            for t in range(2 * r + 1):
                x = ti.min(ti.max(s + off + t - r, 0), ns - 1)
                acc += w[t] * src[x, j, k]
            dst[s, j, k] = acc

    @ti.kernel
    def prodcorr0(ga: nd3f, gb: nd3f, dst: nd3f, w: nd1f, r: ti.i32, off: ti.i32):
        ns = ga.shape[0]
        for s, j, k in ti.ndrange(dst.shape[0], dst.shape[1], dst.shape[2]):
            acc = 0.0
            for t in range(2 * r + 1):
                x = ti.min(ti.max(s + off + t - r, 0), ns - 1)
                acc += w[t] * (ga[x, j, k] * gb[x, j, k])
            dst[s, j, k] = acc

    @ti.kernel
    def corr12(src: nd3f, dst: nd3f, w: nd1f, r: ti.i32, axis: ti.i32):
        """Along y (axis 1) or z (2), periodic as the box."""
        n1, n2 = src.shape[1], src.shape[2]
        for s, j, k in ti.ndrange(dst.shape[0], dst.shape[1], dst.shape[2]):
            acc = 0.0
            for t in range(2 * r + 1):
                if axis == 1:
                    y = (j + t - r) % n1
                    y = y + n1 if y < 0 else y
                    acc += w[t] * src[s, y, k]
                else:
                    z = (k + t - r) % n2
                    z = z + n2 if z < 0 else z
                    acc += w[t] * src[s, j, z]
            dst[s, j, k] = acc

    @ti.func
    def min_nn(a00, a01, a02, a11, a12, a22):
        """n n (xx yy zz yz xz xy) of the unit eigenvector n of the smallest eigenvalue of a symmetric 3 x 3, by
        cyclic Jacobi rotations; the mean over the eigenvectors that share that eigenvalue (orientation.TIE)."""
        A = ti.Matrix([[a00, a01, a02], [a01, a11, a12], [a02, a12, a22]], ti.f64)
        V = ti.Matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], ti.f64)
        for _ in range(60):
            off = A[0, 1] * A[0, 1] + A[0, 2] * A[0, 2] + A[1, 2] * A[1, 2]
            if off <= 1e-300 or off <= 1e-30 * (A[0, 0] * A[0, 0] + A[1, 1] * A[1, 1] + A[2, 2] * A[2, 2]):
                break
            for pq in ti.static(((0, 1), (0, 2), (1, 2))):
                p, q = ti.static(pq[0], pq[1])
                if A[p, q] != 0.0:
                    th = (A[q, q] - A[p, p]) / (2.0 * A[p, q])
                    sg = 1.0 if th >= 0.0 else -1.0
                    t = sg / (ti.abs(th) + ti.sqrt(th * th + 1.0))
                    c = 1.0 / ti.sqrt(t * t + 1.0)
                    s = t * c
                    for kk in ti.static(range(3)):
                        akp, akq = A[kk, p], A[kk, q]
                        A[kk, p] = c * akp - s * akq
                        A[kk, q] = s * akp + c * akq
                    for kk in ti.static(range(3)):
                        apk, aqk = A[p, kk], A[q, kk]
                        A[p, kk] = c * apk - s * aqk
                        A[q, kk] = s * apk + c * aqk
                    for kk in ti.static(range(3)):
                        vkp, vkq = V[kk, p], V[kk, q]
                        V[kk, p] = c * vkp - s * vkq
                        V[kk, q] = s * vkp + c * vkq
        lo = ti.min(A[0, 0], A[1, 1], A[2, 2])
        cut = lo + TIE * ti.max(A[0, 0], A[1, 1], A[2, 2], 0.0)
        nn = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        m = 0.0
        for c in ti.static(range(3)):
            if A[c, c] <= cut:
                nn += ti.Vector([V[0, c] * V[0, c], V[1, c] * V[1, c], V[2, c] * V[2, c], V[1, c] * V[2, c],
                                 V[0, c] * V[2, c], V[0, c] * V[1, c]])
                m += 1.0
        return nn / m

    @ti.kernel
    def eig_lines(S00: nd3f, S01: nd3f, S02: nd3f, S11: nd3f, S12: nd3f, S22: nd3f, mask: nd3u, x0: ti.i32,
                  nb: ti.i32, part: nd3f):
        """Per line (s, j) of the slab's core: the sums of n n over its voxels of the phase (part[s, j, 0..5]: xx yy
        zz yz xz xy) and their number (part[s, j, 6])."""
        n0 = mask.shape[0]
        for s, j in ti.ndrange(S00.shape[0], S00.shape[1]):
            a = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            if s < nb:
                x = (x0 + s) % n0
                for k in range(S00.shape[2]):
                    if mask[x, j, k] != 0:
                        q = min_nn(S00[s, j, k], S01[s, j, k], S02[s, j, k], S11[s, j, k], S12[s, j, k],
                                   S22[s, j, k])
                        a += ti.Vector([q[0], q[1], q[2], q[3], q[4], q[5], 1.0])
            for c in ti.static(range(7)):
                part[s, j, c] = a[c]

    return {"prog": _prog(), "line": line, "window": window, "top": top, "top_f": top_f, "take": take,
            "sqrt_slab": sqrt_slab, "corr0": corr0, "prodcorr0": prodcorr0, "corr12": corr12, "eig": eig_lines}


# ---------------------------------------------------------------- the steps
def _spread(K, src, lim, above, R, out, tmp):
    """thickness._spread on the device: out = squared periodic distance to the nearest seed (<= R^2, FAR or more
    beyond)."""
    K["line"](src, int(lim), int(bool(above)), int(R), out)
    K["window"](out, tmp, int(R), 1)
    K["window"](tmp, out, int(R), 0)


def _top(K, a, R):
    K["top"](a)
    t = int(K["top_f"][None])
    return FAR if t > R * R else t


def _distance2_dev(K, mask_d, shape):
    """thickness.distance2 on the device: (D2 ndarray, top)."""
    import taichi as ti
    out = ti.ndarray(ti.i32, shape)
    tmp = ti.ndarray(ti.i32, shape)
    R, most = 8, int(sum((n // 2) ** 2 for n in shape) ** 0.5) + 1
    while True:
        R = min(R, most)
        _spread(K, mask_d, 0, False, R, out, tmp)
        top = _top(K, out, R)
        if top < FAR or R >= most:
            del tmp
            return out, top
        R *= 2


def _reserve(nbytes, log=None):
    """(a place on the GPU in the solves' ledger, "") - None on the CPU kernels or without a ledger - or (None, why)
    when the memory free does not hold the analysis: it would spill into shared system memory and crawl."""
    if _mode() == "cpu":
        return None, ""
    want = nbytes + 1.5e9                                              # + Taichi's context and memory pool
    try:
        from .solvers import amr_fv as AF
        slot = AF._GpuSlot(want, None, log, exact=True)
        slot.__enter__()
    except Exception:                                                  # noqa: BLE001
        return None, ""
    if slot.need < want:
        slot.__exit__(None, None, None)
        return None, f"it needs {want / 1e9:.1f} GB on the GPU, {slot.need / 1e9:.1f} GB can be used"
    return slot, ""


def _gpu_run(what, fn, nbytes, log=None):
    """fn(K) on the device with a place on the card; None (the reason in the notes) when it cannot run there."""
    slot, why = _reserve(nbytes, log or _STATE["log"])
    if why:
        _fell(why, what)
        return None
    try:
        if not self_check(log, keep=True) or _start() is None:
            _fell(_STATE["why"], what)
            return None
        return fn(_STATE["kern"])
    except Exception as e:                                             # noqa: BLE001
        _STATE["why"] = f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
        _fell(_STATE["why"], what)
        return None
    finally:
        _finish()
        if slot is not None:
            slot.__exit__(None, None, None)


def distance2(mask, log=None, _checked=False):
    """thickness.distance2 on the GPU: (D2 int32, top), or None when it cannot run there."""
    import taichi as ti
    mask = np.ascontiguousarray(mask, bool)
    shape = mask.shape
    if mask.all():
        raise ValueError("the phase fills the box: no boundary to measure a distance to")

    def run(K):
        m = ti.ndarray(ti.u8, shape)
        m.from_numpy(mask.view(np.uint8))
        D2, top = _distance2_dev(K, m, shape)
        return D2.to_numpy(), top
    if _checked:
        return run(_STATE["kern"])
    return _gpu_run("distance transform", run, 9.0 * mask.size, log)


def radii(mask, n=None, log=None, _checked=False):
    """thickness.radii on the GPU (the same float32 radii, bit for bit), or None when it cannot run there."""
    import taichi as ti
    from . import thickness as TH
    n = TH.N_SIZES if n is None else n
    mask = np.ascontiguousarray(mask, bool)
    shape = mask.shape

    def run(K):
        t0 = time.time()
        m = ti.ndarray(ti.u8, shape)
        m.from_numpy(mask.view(np.uint8))
        D2, top = _distance2_dev(K, m, shape)
        del m
        near = ti.ndarray(ti.i32, shape)
        tmp = ti.ndarray(ti.i32, shape)
        code = ti.ndarray(ti.u8, shape)
        code.fill(0)
        rr = TH.sizes(top, n)
        for c, r in enumerate(rr):
            r2 = r * r * (1.0 - 1e-12)
            _spread(K, D2, int(math.ceil(r2)), True, int(math.ceil(r)), near, tmp)
            K["take"](near, float(r2), code, c + 1)
        out = np.concatenate([[0.0], rr]).astype(np.float32)[code.to_numpy()]
        _ran("local thickness", t0)
        return out
    if not mask.any():
        return np.zeros(shape, np.float32)
    if mask.all():
        raise ValueError("the phase fills the box: no boundary to measure a distance to")
    if _checked:
        return run(_STATE["kern"])
    return _gpu_run("local thickness", run, 14.0 * mask.size, log)


def _weights(sigma, order, r):
    """scipy's correlation weights of gaussian_filter1d (truncate 4): out[i] = sum_t w[t] x[i + t - r]."""
    from scipy.ndimage import gaussian_filter1d
    L = 4 * r + 9
    x = np.zeros(L)
    c = L // 2
    x[c] = 1.0
    y = gaussian_filter1d(x, sigma, order=order, mode="wrap")
    return np.array([y[c - (t - r)] for t in range(2 * r + 1)])


def structure_tensor_axes(mask, sigma=None, rho=None, log=None, _checked=False):
    """orientation.structure_tensor_axes on the GPU: (sum of n n over the voxels of the phase, their number), or None
    when it cannot run there."""
    import taichi as ti
    from . import orientation as OR
    sigma = OR.SIGMA if sigma is None else sigma
    rho = OR.RHO if rho is None else rho
    mask = np.ascontiguousarray(mask, bool)
    shape = mask.shape
    if not mask.any() or mask.all():
        return np.zeros((3, 3)), 0
    rs, rr = OR._reach(sigma), OR._reach(rho)
    m = rs + rr
    w0, w1, wr = _weights(sigma, 0, rs), _weights(sigma, 1, rs), _weights(rho, 0, rr)
    plane = shape[1] * shape[2]
    # the slab's buffers: d, two temporaries and g (6 of ns planes), the six smoothed products and two temporaries
    # (8 of nb planes), in double precision
    nb = int((SLAB_BYTES / (8.0 * plane) - 12 * m) // 14)            # 8 plane (6 (nb + 2 m) + 8 nb) <= SLAB_BYTES
    nb = max(8, min(nb, shape[0]))
    ns = nb + 2 * m

    def run(K):
        t0 = time.time()
        md = ti.ndarray(ti.u8, shape)
        md.from_numpy(mask.view(np.uint8))
        D2, _ = _distance2_dev(K, md, shape)
        W = {}
        for key, arr in (("w0", w0), ("w1", w1), ("wr", wr)):
            W[key] = ti.ndarray(ti.f64, len(arr))
            W[key].from_numpy(arr)
        d = ti.ndarray(ti.f64, (ns,) + shape[1:])
        t1 = ti.ndarray(ti.f64, (ns,) + shape[1:])
        t2 = ti.ndarray(ti.f64, (ns,) + shape[1:])
        g = [ti.ndarray(ti.f64, (ns,) + shape[1:]) for _ in range(3)]
        c1 = ti.ndarray(ti.f64, (nb,) + shape[1:])
        c2 = ti.ndarray(ti.f64, (nb,) + shape[1:])
        Sp = [ti.ndarray(ti.f64, (nb,) + shape[1:]) for _ in range(6)]
        part = ti.ndarray(ti.f64, (nb, shape[1], 7))
        A, cnt = np.zeros(6), 0.0
        pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
        for x0 in range(0, shape[0], nb):
            K["sqrt_slab"](D2, x0, m, d)
            for a in range(3):
                # scipy's order: x, then y, then z
                K["corr0"](d, t1, W["w1" if a == 0 else "w0"], rs, 0)
                K["corr12"](t1, t2, W["w1" if a == 1 else "w0"], rs, 1)
                K["corr12"](t2, g[a], W["w1" if a == 2 else "w0"], rs, 2)
            for q, (a, b) in enumerate(pairs):
                K["prodcorr0"](g[a], g[b], c1, W["wr"], rr, m)
                K["corr12"](c1, c2, W["wr"], rr, 1)
                K["corr12"](c2, Sp[q], W["wr"], rr, 2)
            K["eig"](Sp[0], Sp[1], Sp[2], Sp[3], Sp[4], Sp[5], md, x0, min(nb, shape[0] - x0), part)
            p = part.to_numpy().reshape(-1, 7).sum(axis=0)
            A += p[:6]
            cnt += p[6]
        T = np.array([[A[0], A[5], A[4]], [A[5], A[1], A[3]], [A[4], A[3], A[2]]])
        _ran("structure tensor", t0)
        return T, int(round(cnt))
    if _checked:
        return run(_STATE["kern"])
    return _gpu_run("structure tensor", run, 9.0 * mask.size + 8.0 * plane * (6 * ns + 8 * nb), log)


# ---------------------------------------------------------------- the check
def self_check(log=None, keep=False):
    """Before the first use in a process: the GPU's distances, radii and structure tensor against the CPU's on a
    40 x 36 x 33 cell of overlapping turned platelets (odd and even edges). True when the distances and radii are
    equal and the tensor agrees within CHECK_TOL; kept for the process. keep: leave Taichi running (a use follows)."""
    if _STATE["checked"] is not None:
        return _STATE["checked"]
    from . import orientation as OR
    from . import thickness as TH
    t0 = time.time()
    ok, why = False, ""
    notes = list(_STATE["notes"])                                      # the check's own analyses are not the run's
    try:
        if _start() is None:
            raise RuntimeError(_STATE["why"] or "no Taichi backend")
        rng = np.random.default_rng(5)
        shape = (40, 36, 33)
        g = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1).astype(float)
        mask = np.zeros(shape, bool)
        for _ in range(14):
            q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
            c = rng.uniform(0, 1, 3) * shape
            dv = g - c
            dv -= np.round(dv / shape) * shape
            loc = dv @ q
            mask |= (loc[..., 0] / 9.0) ** 2 + (loc[..., 1] / 9.0) ** 2 + (loc[..., 2] / 2.5) ** 2 <= 1.0
        _STATE["busy"] = True
        try:
            D_ref, top_ref = TH.distance2(mask)
            r_ref = TH.radii(~mask)
            A_ref, n_ref = OR.structure_tensor_axes(mask)
        finally:
            _STATE["busy"] = False
        D_gpu, top_gpu = distance2(mask, _checked=True)
        r_gpu = radii(~mask, _checked=True)
        A_gpu, n_gpu = structure_tensor_axes(mask, _checked=True)
        dt = float(np.abs(A_gpu - A_ref).max() / max(np.abs(A_ref).max(), 1e-300))
        ok = (np.array_equal(D_ref, D_gpu) and top_ref == top_gpu and np.array_equal(r_ref, r_gpu)
              and n_ref == n_gpu and dt < CHECK_TOL)
        why = (f"distances {'equal' if np.array_equal(D_ref, D_gpu) else 'DIFFER'}, radii "
               f"{'equal' if np.array_equal(r_ref, r_gpu) else 'DIFFER'}, structure tensor within {dt:.1e}")
    except Exception as e:                                             # noqa: BLE001
        ok, why = False, f"the kernels failed: {type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"
    finally:
        _STATE["notes"] = notes
        if not (keep and ok):
            _finish()
    _STATE["checked"] = bool(ok)
    _STATE["why"] = why
    if log is not None:
        log(f"    grain analysis on the GPU: self-check {'passed' if ok else 'FAILED - the CPU from here'} ({why}; "
            f"{time.time() - t0:.1f} s)")
    return ok
