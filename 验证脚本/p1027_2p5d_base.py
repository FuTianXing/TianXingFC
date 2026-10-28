#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1027 号：2.5D 升维底座——离散角向算子的本征检验与一维退化。

第 1018、1023 号把一维装置的三条边界摸清了：对 m 无感、只能承载实标量
（故只能线偏振）、漏掉 M=±4 的三分之一方位能量。三条是同一结构限制的
三个侧面，出路是升维。

本轮只做底座，不加模：把 theta 方向从"解析对角化"改成离散网格，phi 方向
保留为傅里叶模。判据全部针对"角向算子写对没有"，以及"m=0 时退化回一维
已知结果"，另加一条网格收敛判据确认偏差是离散误差而非结构错。

角向算子（u = r*Phi，phi 模 m）：
    A_m u = (1/sin t) d/dt (sin t du/dt) - m^2/sin^2 t u
本征函数 P_l^m(cos t)，本征值 -l(l+1)。

网格 theta_j = (j+1/2) dtheta（半格偏移，极点在网格外），有限体积通量形式：
    [sin t_{j+1/2}(u_{j+1}-u_j) - sin t_{j-1/2}(u_j-u_{j-1})] / (dtheta^2 sin t_j)
极点处 sin t_{-1/2}=0 自动给零通量，对 m=0 与 m!=0 都正确。

判据 D1 至 D5。设计与理论期望见
内部草稿/判据设计-2.5D升维底座：离散角向算子的本征检验与一维退化（第1027号）.md
"""
import numpy as np
from scipy.special import lpmv

H = 0.1
NR = 800
R_MAX = 80.0
DT = 0.005
TMAX = 100.0
T_WIN = (60.0, 95.0)
R_PROBE = 40.0
NTH = 24
OM = 0.5
W0 = 2 * OM
MU = 0.25
MTOT = 1.0
SIG = 0.8
FAIL = []


def make_grid(nth):
    th = (np.arange(nth) + 0.5) * (np.pi / nth)
    dth = np.pi / nth
    return th, dth, np.sin(th), np.sin(th + dth / 2), np.sin(th - dth / 2)


def ang_op(u, m, g):
    """单个 m 的角向算子，u 形状 (..., len(g[0]))。"""
    th, dth, STH, SP, SM = g
    u = np.asarray(u, dtype=float)
    out = np.empty_like(u)
    out[..., 1:-1] = (SP[1:-1] * (u[..., 2:] - u[..., 1:-1])
                      - SM[1:-1] * (u[..., 1:-1] - u[..., :-2])) \
        / (dth ** 2 * STH[1:-1])
    out[..., 0] = SP[0] * (u[..., 1] - u[..., 0]) / (dth ** 2 * STH[0])
    out[..., -1] = -SM[-1] * (u[..., -1] - u[..., -2]) / (dth ** 2 * STH[-1])
    if m != 0:
        out -= m * m / STH ** 2 * u
    return out


def ybar(ell, th):
    """归一化的实球谐（m=0）：sqrt((2l+1)/4pi) P_l(cos t)。"""
    return np.sqrt((2 * ell + 1) / (4 * np.pi)) * lpmv(0, ell, np.cos(th))


def run_25d(g, m=0, ell_src=2, dt=DT, tmax=TMAX):
    """2.5D：径向一维差分 + theta 网格，phi 为单一模 m。"""
    th, dth, STH, SP, SM = g
    nth = th.size
    r = (np.arange(NR) + 0.5) * H
    h2 = H * H
    a_k = (MTOT / OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * MU * a_k ** 2 * OM ** 2
    W = (2 * np.pi * SIG ** 2) ** -1.5 * np.exp(-r ** 2 / (2 * SIG ** 2))
    Y = ybar(ell_src, th)
    ipr = int(np.argmin(np.abs(r - R_PROBE)))
    nsteps = int(tmax / dt)
    rec = np.zeros((nsteps, nth))
    u0 = np.zeros((NR, nth))
    u1 = np.zeros((NR, nth))
    inv_r2 = 1.0 / r ** 2
    for k in range(nsteps):
        tk = (k + 1) * dt
        lapr = np.empty_like(u1)
        lapr[1:-1] = (u1[2:] - 2 * u1[1:-1] + u1[:-2]) / h2
        lapr[0] = (u1[1] - 3 * u1[0]) / h2
        lapr[-1] = (2 * u1[-2] - 2 * u1[-1]) / h2
        ang = ang_op(u1, m, g) * inv_r2[:, None]
        src = (r[:, None] * (8 * np.pi * Aq * np.sin(W0 * tk) * W[:, None])) \
            * Y[None, :]
        u2 = 2 * u1 - u0 + dt ** 2 * (lapr + ang + src)
        u0, u1 = u1, u2
        rec[k] = u1[ipr]
    t = (np.arange(nsteps) + 1) * dt
    return t, rec, Aq, W, r, Y


def run_1d(ell=2, dt=DT, tmax=TMAX):
    """第 1016 号的一维装置，作退化对照。"""
    r = (np.arange(NR) + 0.5) * H
    n = r.size
    h2 = H * H
    geo = ell * (ell + 1.0) / r ** 2
    a_k = (MTOT / OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * MU * a_k ** 2 * OM ** 2
    W = (2 * np.pi * SIG ** 2) ** -1.5 * np.exp(-r ** 2 / (2 * SIG ** 2))
    ipr = int(np.argmin(np.abs(r - R_PROBE)))
    nsteps = int(tmax / dt)
    rec = np.zeros(nsteps)
    v0 = np.zeros(n)
    v1 = np.zeros(n)
    for k in range(nsteps):
        tk = (k + 1) * dt
        lap = np.zeros(n)
        lap[1:-1] = (v1[2:] - 2 * v1[1:-1] + v1[:-2]) / h2
        lap[0] = (v1[1] - 3 * v1[0]) / h2
        lap[-1] = (2 * v1[-2] - 2 * v1[-1]) / h2
        src = r * (8 * np.pi * Aq * np.sin(W0 * tk) * W)
        v2 = 2 * v1 - v0 + dt ** 2 * (lap - geo * v1 + src)
        v0, v1 = v1, v2
        rec[k] = v1[ipr]
    t = (np.arange(nsteps) + 1) * dt
    return t, rec, Aq, W, r


def amp_ls(t, s):
    m = (t >= T_WIN[0]) & (t <= T_WIN[1])
    tt = t[m]
    ss = s[m]
    M = np.column_stack([np.cos(W0 * tt), np.sin(W0 * tt), np.ones_like(tt)])
    c, *_ = np.linalg.lstsq(M, ss, rcond=None)
    return np.hypot(c[0], c[1])


def dev_25d(g, dt=DT):
    t25, rec25, Aq, W, r, Y = run_25d(g, m=0, ell_src=2, dt=dt)
    th, dth = g[0], g[1]
    w_th = dth * np.sin(th)
    den = np.sum(Y ** 2 * w_th)
    proj = np.sum(rec25 * Y[None, :] * w_th[None, :], axis=1) / den
    return amp_ls(t25, proj)


def chk(x):
    """判据量必须先过有限性检查，否则 NaN 在阈值比较里恒为假、失败会被吞。"""
    return np.isfinite(x)


def main():
    print("第 1027 号：2.5D 升维底座（角向算子本征 + 一维退化 + 网格收敛）")
    g24 = make_grid(24)
    print("网格：NTH=24 (dtheta=%.4f)；收敛档 NTH=32 (dtheta=%.4f)"
          % (g24[1], make_grid(32)[1]))

    print("\n[D1] A_0 作用于 P_2(cos t)，应给 -6 P_2（NTH=24，限 5%）")
    P2 = lpmv(0, 2, np.cos(g24[0]))
    a = ang_op(P2, 0, g24)
    dev1 = np.max(np.abs(a + 6.0 * P2)) / np.max(np.abs(6.0 * P2))
    print("  相对误差 %.4e" % dev1)
    if dev1 > 0.05:
        FAIL.append("D1")
        print("  D1 FAIL")
    else:
        print("  D1 PASS")

    print("\n[D2] A_2 作用于 P_2^2，应给 -6 P_2^2（NTH=24，限 5%）")
    P22 = lpmv(2, 2, np.cos(g24[0]))
    a = ang_op(P22, 2, g24)
    dev2 = np.max(np.abs(a + 6.0 * P22)) / np.max(np.abs(6.0 * P22))
    print("  相对误差 %.4e" % dev2)
    if dev2 > 0.05:
        FAIL.append("D2")
        print("  D2 FAIL")
    else:
        print("  D2 PASS")

    print("\n[D3] A_4 作用于 P_4^4，应给 -20 P_4^4（NTH=24，限 5%）")
    P44 = lpmv(4, 4, np.cos(g24[0]))
    a = ang_op(P44, 4, g24)
    dev3 = np.max(np.abs(a + 20.0 * P44)) / np.max(np.abs(20.0 * P44))
    print("  相对误差 %.4e" % dev3)
    if dev3 > 0.05:
        FAIL.append("D3")
        print("  D3 FAIL")
    else:
        print("  D3 PASS")

    t1, rec1, Aq1, W1, r1 = run_1d(ell=2)
    v1 = amp_ls(t1, rec1)

    print("\n[D4] m=0、Y20 源：2.5D 远场 vs 一维 l=2（NTH=24，限 3%）")
    v24 = dev_25d(g24, DT)
    if not chk(v24):
        FAIL.append("D4")
        print("  D4 FAIL：NTH=24 档返回非有限值")
        dev4 = np.inf
    else:
        dev4 = abs(v24 / v1 - 1.0)
        print("  2.5D v_far = %.6f   一维 v_far = %.6f   偏差 %.4f"
              % (v24, v1, dev4))
        if dev4 > 0.03:
            FAIL.append("D4")
            print("  D4 FAIL：二维底座未退化到一维")
        else:
            print("  D4 PASS")

    print("\n[D5] theta 加密后偏差应下降（证明是离散误差）")
    g32 = make_grid(32)
    dt32 = 0.004
    print("  NTH=32, dt=%.4f（角向 CFL 比 %.3f，须 <1）"
          % (dt32, dt32 ** 2 / (0.05 ** 2 * g32[1] ** 2)))
    v32 = dev_25d(g32, dt32)
    if not chk(v32):
        FAIL.append("D5")
        print("  D5 FAIL：NTH=32 档返回非有限值（角向 CFL 未满足）")
    else:
        dev5 = abs(v32 / v1 - 1.0)
        print("  NTH=32: v_far = %.6f  偏差 %.4f（要求 < %.4f）"
              % (v32, dev5, dev4))
        if dev5 >= dev4:
            FAIL.append("D5")
            print("  D5 FAIL：偏差不随网格下降，不是离散误差")
        else:
            print("  D5 PASS：偏差 %.4f -> %.4f，随网格下降，底座可用"
                  % (dev4, dev5))

    print("\n判据 %d/5" % (5 - len(FAIL)) + ("，FAIL: %s" % FAIL if FAIL else ""))


if __name__ == "__main__":
    main()
