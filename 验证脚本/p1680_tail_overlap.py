# -*- coding: utf-8 -*-
r"""
p1680_tail_overlap.py

[1680] S6 包层尾重叠测量：把第 1676 号的 X6 判据读出来。

第 1676 号判 S6 包层窗口的两处错配：窗口约束的是宿主锁定 kappa_phi，不是钉扎
强度 K_pin；7.07 是 2*pi*xi，不是第 916 号的二阶矩宽。留下的唯一剩余项是尾
重叠：125 站斑块落在包层指数尾里，它会不会把有效包层宽度拉出洛伦兹窗。

判据（先立期望，后跑）：
  Y1 一维参考：无斑块 kink 的全局二阶矩宽 = 3.63（第 916 号洛伦兹窗边，
     K=1/(16pi^2)），尾部衰减长度 xi = 2.0。
  Y2 一维尾宽：斑块存在时，两侧尾部衰减长度仍 = 2.0（10% 内）——斑块不改变
     渐近宽度，这是第 1676 号对象分离的直接读数。
  Y3 一维全局宽：斑块存在时全局二阶矩宽与参考比，若 >=1 则斑块只展平核心、
     不压缩剖面；若 <<1 则 1641 的压缩图像在剖面宽上成立。
  Y4 三维环外带：第 1641 号环模型（K_base=1/(16pi^2)、K_pin=1、125 站斑块）的
     外带（rho 3 至 4）宽与外带参考 3.63 比，给 R_outer。
  Y5 三维半径依赖：近带（rho 0 至 2）到外带的宽度剖面，若单调趋向 3.63，则
     斑块是局域扰动；若外带仍被压到 K_pin 口径，则 1641 图像在全局成立。
  Y6 余量账：R = 外带宽 / 3.6276；宿主须满足 l*_host >= 3.6276/R（第 1676 号
     X6 判法）。R 接近 1 时窗口几乎不设额外余量。

运行：python 验证脚本/p1680_tail_overlap.py --mode 1d
      python 验证脚本/p1680_tail_overlap.py --mode 3d
      python 验证脚本/p1680_tail_overlap.py --mode all
确定性。一维数秒；三维 L-BFGS 约数分钟。
"""

import argparse
import numpy as np
from scipy.optimize import minimize

K = 1.0
K_BASE = 1.0 / (16.0 * np.pi ** 2)      # 0.00633257，洛伦兹窗边
K_PIN = 1.0
L = 512
XC = L // 2
PATCH_HALF = 2
L_STAR_HOST = np.pi / np.sqrt(3.0) * 2.0  # 3.6276，洛伦兹窗边的二阶矩宽
L_STAR_PIN = 0.5 / np.sqrt(3.0)           # 0.2887，K_pin=1 口径


def kink_init(x, xi=2.0, xc=XC):
    return x + 0.5 * (1.0 + np.tanh((x - xc) / xi))


def energy_1d(u, Kfield, ubias):
    d = u[1:] - u[:-1] - 1.0
    eg = 0.5 * K * float(np.sum(d * d))
    ep = float(np.sum(Kfield * (1.0 - np.cos(2.0 * np.pi * (u - ubias)))))
    return eg + ep


def grad_1d(u, Kfield, ubias):
    g = np.zeros_like(u)
    d = u[1:] - u[:-1] - 1.0
    g[:-1] -= K * d
    g[1:] += K * d
    g += 2.0 * np.pi * Kfield * np.sin(2.0 * np.pi * (u - ubias))
    return g


def minimize_1d(u_init, Kfield, ubias):
    u = u_init.copy()
    free = np.ones(L, dtype=bool)
    free[0] = free[-1] = False
    x0 = u[free]

    def fun(x):
        uu = u.copy()
        uu[free] = x
        return energy_1d(uu, Kfield, ubias), grad_1d(uu, Kfield, ubias)[free]

    res = minimize(fun, x0, jac=True, method="L-BFGS-B",
                   options={"maxiter": 20000, "ftol": 1e-15, "gtol": 1e-10})
    u[free] = res.x
    return u, res


def width_1d(u, lo=None, hi=None):
    d = u[1:] - u[:-1] - 1.0
    rho = 0.5 * K * d * d
    xm = np.arange(L - 1) + 0.5
    dist = np.abs(xm - XC)
    if lo is not None:
        rho = np.where(dist >= lo, rho, 0.0)
    if hi is not None:
        rho = np.where(dist <= hi, rho, 0.0)
    s = float(rho.sum())
    if s <= 0:
        return float("nan"), float("nan"), 0.0
    xc = float((xm * rho).sum() / s)
    var = float(((xm - xc) ** 2 * rho).sum() / s)
    return 2.0 * np.sqrt(var), xc, s


def tail_xi(u, xc, side, lo=6, hi=20):
    x = np.arange(L, dtype=float)
    if side == "R":
        base = x + 1.0
        dist = x - xc
    else:
        base = x
        dist = xc - x
    v = u - base
    mask = (dist >= lo) & (dist <= hi) & (np.abs(v) > 1e-10)
    if mask.sum() < 3:
        return float("nan"), None
    coef = np.polyfit(dist[mask], np.log(np.abs(v[mask])), 1)
    return -1.0 / coef[0], coef


def run_1d():
    x = np.arange(L, dtype=float)
    patch = (np.abs(x - XC) <= PATCH_HALF)
    u0 = kink_init(x)

    Kref = np.full(L, K_BASE)
    uref, rref = minimize_1d(u0, Kref, np.zeros(L))
    wref, cref, eref = width_1d(uref)
    wref_near = width_1d(uref, 0.0, 3.0)[0]
    wref_far = width_1d(uref, 5.0, 20.0)[0]

    Kpat = K_BASE + K_PIN * patch
    upat = 0.5 * patch.astype(float)
    upat, rpat = minimize_1d(u0, Kpat, upat)
    wpat, cpat, epat = width_1d(upat)
    wpat_near = width_1d(upat, 0.0, 3.0)[0]
    wpat_far = width_1d(upat, 5.0, 20.0)[0]

    print("[1D] K_BASE = %.8f  L_STAR_HOST = %.4f  L_STAR_PIN = %.4f"
          % (K_BASE, L_STAR_HOST, L_STAR_PIN))
    xr_ref, _ = tail_xi(uref, XC, "R")
    xl_ref, _ = tail_xi(uref, XC, "L")
    xr_pat, _ = tail_xi(upat, XC, "R")
    xl_pat, _ = tail_xi(upat, XC, "L")
    print("[1D] ref   global=%.4f near=%.4f far=%.4f  xi_R=%.4f xi_L=%.4f  "
          "E=%.6f  nit=%d ok=%s"
          % (wref, wref_near, wref_far, xr_ref, xl_ref,
             energy_1d(uref, Kref, np.zeros(L)), rref.nit, rref.success))
    print("[1D] patch global=%.4f near=%.4f far=%.4f  xi_R=%.4f xi_L=%.4f  "
          "E=%.6f  nit=%d ok=%s"
          % (wpat, wpat_near, wpat_far, xr_pat, xl_pat,
             energy_1d(upat, Kpat, upat), rpat.nit, rpat.success))
    print("[1D] global ratio = %.4f  xi_R ratio = %.4f  xi_L ratio = %.4f"
          % (wpat / wref, xr_pat / xr_ref, xl_pat / xl_ref))
    return dict(wref=wref, wref_far=wref_far, wpat=wpat,
                wpat_near=wpat_near, wpat_far=wpat_far,
                xr_ref=xr_ref, xl_ref=xl_ref, xr_pat=xr_pat, xl_pat=xl_pat,
                uref=uref, upat=upat)


# ---------------- 3D：第 1641 号环模型，K_BASE 换到洛伦兹窗边 ----------------

N = 32
R = 4.0
N_SEG = 96
NHAT = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
E1 = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
E2 = np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0)


def loop_points(radius, center, n_seg=N_SEG):
    phi = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    return center[None, :] + radius * (np.cos(phi)[:, None] * E1[None, :]
                                       + np.sin(phi)[:, None] * E2[None, :])


def solid_angle_field(pts, rgrid):
    p0 = pts[0]
    omega = np.zeros(rgrid.shape[:3], dtype=float)
    a = p0[None, None, None, :] - rgrid
    for i in range(len(pts)):
        b = pts[i][None, None, None, :] - rgrid
        c = pts[(i + 1) % len(pts)][None, None, None, :] - rgrid
        det = np.einsum("...i,...i->...", a, np.cross(b, c))
        la = np.linalg.norm(a, axis=-1)
        lb = np.linalg.norm(b, axis=-1)
        lc = np.linalg.norm(c, axis=-1)
        den = (la * lb * lc
               + np.einsum("...i,...i->...", a, b) * lc
               + np.einsum("...i,...i->...", b, c) * la
               + np.einsum("...i,...i->...", c, a) * lb)
        omega += 2.0 * np.arctan2(det, den)
    return omega


def build_3d():
    global CX, CY, CZ, IX, IY, IZ, rgrid, u0, u_static, on_plane, inside, rho3
    global dgrid, bnd, CUBE125
    CX = CY = CZ = N // 2
    IX, IY, IZ = np.indices((N, N, N))
    rgrid = np.stack([IX - CX, IY - CY, IZ - CZ], axis=-1).astype(float)
    u0 = (IX + IY + IZ).astype(float)
    center = np.array([CX, CY, CZ], dtype=float)
    pts = loop_points(R, center)
    omega = solid_angle_field(pts - center[None, :], rgrid)
    dgrid = np.einsum("...i,i->...", rgrid, NHAT)
    rho = np.linalg.norm(rgrid - dgrid[..., None] * NHAT[None, None, None, :], axis=-1)
    on_plane = np.abs(dgrid) < 1e-9
    inside = rho < R
    ref_idx = np.unravel_index(
        np.argmin(np.linalg.norm(rgrid - 0.6 * NHAT[None, None, None, :], axis=-1)),
        rgrid.shape[:3])
    sign_ref = float(np.sign(omega[ref_idx])) or 1.0
    omega = np.where(on_plane & inside, sign_ref * 2.0 * np.pi, omega)
    omega = np.where(on_plane & ~inside, 0.0, omega)
    u_static = u0 + omega / (4.0 * np.pi)
    XCb, YCb, ZCb = IX - CX, IY - CY, IZ - CZ
    rho3 = np.sqrt(rho ** 2 + dgrid ** 2)
    bnd = np.zeros((N, N, N), dtype=bool)
    bnd[0, :, :] = bnd[-1, :, :] = True
    bnd[:, 0, :] = bnd[:, -1, :] = True
    bnd[:, :, 0] = bnd[:, :, -1] = True
    CUBE125 = (np.abs(XCb) <= 2) & (np.abs(YCb) <= 2) & (np.abs(ZCb) <= 2)


def grad_3d(u, Kfield, ubias):
    p = np.pad(u, 1, mode="edge")
    s = (p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1]
         + p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1]
         + p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2])
    return K * (6.0 * u - s) + 2.0 * np.pi * Kfield * np.sin(2.0 * np.pi * (u - ubias))


def energy_3d(u, Kfield, ubias):
    eg = 0.0
    for ax in range(3):
        dd = np.diff(u, axis=ax) - 1.0
        eg += 0.5 * K * float(np.sum(dd * dd))
    ep = float(np.sum(Kfield * (1.0 - np.cos(2.0 * np.pi * (u - ubias)))))
    return eg + ep


def minimize_3d(u_init, Kfield, ubias, maxiter=1200):
    free = ~bnd
    x0 = u_init[free].copy()

    def fun(x):
        u = u_init.copy()
        u[free] = x
        return energy_3d(u, Kfield, ubias), grad_3d(u, Kfield, ubias)[free]

    res = minimize(fun, x0, jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-7,
                            "maxls": 40})
    u = u_init.copy()
    u[free] = res.x
    return u, res


def bond_data(u):
    coords = []
    es = []
    for ax in range(3):
        dd = np.diff(u, axis=ax) - 1.0
        e = 0.5 * K * dd * dd
        sl = [slice(None)] * 3
        sl[ax] = slice(0, N - 1)
        m = rgrid[tuple(sl)].copy()
        m[..., ax] += 0.5
        coords.append(m)
        es.append(e)
    return coords, es


def width_3d(u, band_lo, band_hi):
    num = 0.0
    den = 0.0
    coords, es = bond_data(u)
    for m, e in zip(coords, es):
        dmid = (m[..., 0] + m[..., 1] + m[..., 2]) / np.sqrt(3.0)
        rmid = np.sqrt(np.maximum((m * m).sum(-1) - dmid * dmid, 0.0))
        mask = (rmid >= band_lo) & (rmid < band_hi)
        num += float(np.sum(e[mask] * dmid[mask]))
        den += float(np.sum(e[mask]))
    if den <= 0:
        return float("nan"), 0.0, 0.0
    dc = num / den
    var = 0.0
    for m, e in zip(coords, es):
        dmid = (m[..., 0] + m[..., 1] + m[..., 2]) / np.sqrt(3.0)
        rmid = np.sqrt(np.maximum((m * m).sum(-1) - dmid * dmid, 0.0))
        mask = (rmid >= band_lo) & (rmid < band_hi)
        var += float(np.sum(e[mask] * (dmid[mask] - dc) ** 2))
    return 2.0 * np.sqrt(var / den), dc, den


def run_3d():
    build_3d()
    Kfield = K_BASE + K_PIN * CUBE125
    ubias = 0.5 * CUBE125.astype(float)
    print("[3D] minimizing N=%d, K_BASE=%.6f, K_PIN=%.1f, cube=%d"
          % (N, K_BASE, K_PIN, int(CUBE125.sum())))
    u, res = minimize_3d(u_static, Kfield, ubias)
    print("[3D] nit=%d ok=%s E=%.6f" % (res.nit, res.success, res.fun))
    bands = [(0.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 6.0)]
    out = []
    for lo, hi in bands:
        w, dc, en = width_3d(u, lo, hi)
        out.append((lo, hi, w, dc, en))
        print("[3D] band rho [%.1f,%.1f)  l*=%.4f  d_c=%.3f  E_bond=%.4f"
              % (lo, hi, w, dc, en))
    w_all = width_3d(u, 0.0, 20.0)
    w_in = width_3d(u, 3.0, 4.0)
    w_out = width_3d(u, 4.0, 6.0)
    w_ring = ((w_in[0] * w_in[2] + w_out[0] * w_out[2])
              / (w_in[2] + w_out[2]))
    print("[3D] global [0,20) l*=%.4f  ring avg(inner/outer)=%.4f  "
          "R_outer=%.4f  R_ring=%.4f  R_global=%.4f"
          % (w_all[0], w_ring, w_in[0] / 3.6276,
             w_ring / 3.6276, w_all[0] / 3.6276))
    return out, w_all[0], w_in[0], w_out[0], w_ring


def make_fig(w1, w3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    x = np.arange(L - 1) + 0.5 - XC
    for tag, u, ls in [("ref", w1["uref"], "-"), ("patch", w1["upat"], "--")]:
        d = u[1:] - u[:-1] - 1.0
        rho = 0.5 * d * d
        ax.plot(x, rho, ls, lw=1.4, label=tag)
    ax.set_xlim(-14, 14)
    ax.set_xlabel("x - x_c (lattice)")
    ax.set_ylabel(r"$\rho=(k/2)(\Delta u-1)^2$")
    ax.set_title("(a) 1D kink excess density")
    ax.legend(frameon=False)

    ax = axes[1]
    out = w3[0]
    labels = ["0-2", "2-3", "3-4", "4-6"]
    widths = [row[2] for row in out]
    ax.plot(np.arange(len(widths)), widths, "o-", lw=1.4, color="#2b6cb0")
    ax.axhline(3.6276, color="0.45", ls=":", lw=1.0, label="host 3.6276")
    ax.set_xticks(np.arange(len(widths)))
    ax.set_xticklabels(labels)
    ax.set_xlabel(r"$\rho$ band")
    ax.set_ylabel(r"$l^*$")
    ax.set_title("(b) 3D radial-band width")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("images/p1680_tail_overlap.png", dpi=160)
    print("[FIG] images/p1680_tail_overlap.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["1d", "3d", "all"], default="all")
    args = ap.parse_args()
    w1 = None
    w3 = None
    if args.mode in ("1d", "all"):
        w1 = run_1d()
    if args.mode in ("3d", "all"):
        w3 = run_3d()
    if w1 is not None:
        print("[VERDICT] Y1 global=%.4f vs 3.6276, xi_R=%.4f xi_L=%.4f; "
              "Y2 xi ratios=%.4f/%.4f; Y3 global ratio=%.4f"
              % (w1["wref"], w1["xr_ref"], w1["xl_ref"],
                 w1["xr_pat"] / w1["xr_ref"], w1["xl_pat"] / w1["xl_ref"],
                 w1["wpat"] / w1["wref"]))
    if w1 is not None and w3 is not None:
        out, w_all, w_in, w_out, w_ring = w3
        print("[VERDICT] Y4 outer=%.4f R_outer=%.4f R_ring=%.4f R_global=%.4f; "
              "Y5 band widths=%s"
              % (w_in, w_in / 3.6276, w_ring / 3.6276, w_all / 3.6276,
                 [round(row[2], 4) for row in out]))
        print("[VERDICT] Y6 host margin: R_outer -> l*_host >= %.4f; "
              "R_ring -> l*_host >= %.4f"
              % (3.6276 / (w_in / 3.6276), 3.6276 / (w_ring / 3.6276)))
        make_fig(w1, w3)
