#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1007 号：绝对系数闭合——补上被漏掉的 j2 因子。

第 1002 号判"绝对系数不闭合"（有势档 0.1042 对解析 2Aq），根因不是装置也不是
"源落离心势垒"，而是解析期望漏了球贝塞尔因子：
    v_far = 8 pi Aq * int j2(w r') W(r') r'^2 dr'
而 2 Aq 相当于假设 j2 恒等于 1（j2 最大值仅 0.2986）。
设计与理论期望见 内部草稿/判据设计-绝对系数闭合：补上被漏掉的j2因子（第1007号）.md
"""
import numpy as np
from scipy.special import spherical_jn

H = 0.1
R_MAX = 200.0
DT = 0.025
TMAX = 180.0
T_WIN = (120.0, 175.0)
OM = 0.5
MU = 0.25
MTOT = 1.0
W0 = 2 * OM
FAIL = []


def profile(h=H, rmax=R_MAX):
    return (np.arange(int(rmax / h)) + 0.5) * h


def gauss_src(r, sig):
    return (2 * np.pi * sig ** 2) ** -1.5 * np.exp(-r ** 2 / (2 * sig ** 2))


def shell_src(r, a, width=0.15):
    """半径 a 的薄壳，归一到 int W 4 pi r^2 dr ~ 1。"""
    return (4 * np.pi * a ** 2) ** -1 * (2 * np.pi * width ** 2) ** -0.5 \
        * np.exp(-(r - a) ** 2 / (2 * width ** 2))


def run(W, pot=True, h=H, dt=DT, tmax=TMAX):
    r = profile(h)
    n = r.size
    h2 = h * h
    geo = 6.0 / r ** 2 if pot else np.zeros(n)
    a = (MTOT / OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * MU * a ** 2 * OM ** 2
    ipr = np.array([int(np.argmin(np.abs(r - p))) for p in (40.0, 60.0, 80.0, 100.0)])
    nsteps = int(tmax / dt)
    rv = np.zeros((ipr.size, nsteps))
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
        rv[:, k] = v1[ipr]
    return dict(t=(np.arange(nsteps) + 1) * dt, v=rv, Aq=Aq)


def amp_ls(res, i=0):
    """最小二乘单频振幅（第 1005 号已证 max|s-mean| 的窗口漂移可达 4%）。"""
    t_all = res["t"]
    m = (t_all >= T_WIN[0]) & (t_all <= T_WIN[1])
    t = t_all[m]
    s = res["v"][i, m]
    M = np.column_stack([np.cos(W0 * t), np.sin(W0 * t), np.ones_like(t)])
    c, *_ = np.linalg.lstsq(M, s, rcond=None)
    return np.hypot(c[0], c[1])


def quad_int(W, h=H, order=2):
    r = profile(h)
    return np.sum(spherical_jn(order, W0 * r) * W * r ** 2 * h)


def measure(W, h=H, dt=DT, order=2, pot=True):
    res = run(W, pot=pot, h=h, dt=dt)
    v = amp_ls(res)
    q = quad_int(W, h=h, order=order)
    return v, 8 * np.pi * res["Aq"] * q, v / (8 * np.pi * res["Aq"] * q), res["Aq"]


def check(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAIL.append(name)


def main():
    print("第 1007 号：绝对系数闭合（补 j2）")
    r = profile()
    sigmas = (0.4, 0.6, 0.8, 1.0)
    print(f"  装置：H={H} DT={DT} 窗口={T_WIN}  w={W0}")

    rows = {}
    for sg in sigmas:
        W = gauss_src(r, sg)
        v, pred, ratio, Aq = measure(W)
        rows[sg] = (v, pred, ratio)
        print(f"    sig={sg:.1f}: v_far={v:.6e}  8piAq*int(j2 W r^2)={pred:.6e}  比值={ratio:.6f}")

    check("S1 绝对系数闭合", abs(rows[0.8][2] - 1.0) < 0.01,
          f"sig=0.8 比值={rows[0.8][2]:.6f}（容差 1%）")
    worst = max(abs(rows[s][2] - 1.0) for s in sigmas)
    check("S2 多档源宽闭合", worst < 0.01,
          f"四档最大偏离={worst:.6f}（容差 1%）")

    As = (1.0, 2.0, 3.0, 4.0)
    rows3 = {}
    for a in As:
        W = shell_src(r, a)
        v, pred, ratio, Aq = measure(W)
        rows3[a] = ratio
        print(f"    薄壳 a={a:.0f}: v_far={v:.6e}  期望={pred:.6e}  比值={ratio:.6f}")
    worst3 = max(abs(rows3[a] - 1.0) for a in As)
    check("S3 薄壳源的 j2 径向律", worst3 < 0.02,
          f"四档最大偏离={worst3:.6f}（容差 2%）")

    # S4 残差随网格收敛
    W08 = gauss_src(profile(0.05), 0.8)
    _, _, ratio_f, _ = measure(W08, h=0.05, dt=0.0125)
    d_coarse = abs(rows[0.8][2] - 1.0)
    d_fine = abs(ratio_f - 1.0)
    check("S4 残差随网格收敛", d_fine < d_coarse,
          f"h=0.1 偏离={d_coarse:.2e}，h=0.05 偏离={d_fine:.2e}，比值={d_fine / d_coarse:.4f}")

    # S5 旧期望对照
    a_orb = (MTOT / OM ** 2) ** (1.0 / 3.0)
    Aq0 = 2 * MU * a_orb ** 2 * OM ** 2
    eight_pi_Aq = 8 * np.pi * Aq0
    old = rows[0.8][0] / (2 * Aq0)
    check("S5 旧期望的对照", abs(old - 1.0) > 0.5,
          f"以 2Aq 作期望时比值={old:.6f}（判 j2 不能省）")

    # S6 与第 1002 号 S4 的交叉核对
    q1, q2 = quad_int(gauss_src(r, 0.4)), quad_int(gauss_src(r, 0.6))
    check("S6 与 1002 号交叉核对", abs(q2 / q1 - 2.096140) < 0.001,
          f"本轮 j2 积分比={q2 / q1:.6f}，第 1002 号记 {2.096140}")

    print("  替身检验（只改判据量，装置不变）：")
    W08 = gauss_src(r, 0.8)
    q2_08 = quad_int(W08)
    r3 = np.sum(spherical_jn(3, W0 * r) * W08 * r ** 2 * H)
    ratio_j3 = rows[0.8][0] / (eight_pi_Aq * r3)
    check("T1 阶数替身（j3）使 S1 FAIL", abs(ratio_j3 - 1.0) > 0.01,
          f"j3 期望下比值={ratio_j3:.6f}，偏离={abs(ratio_j3 - 1):.4f}")

    q_const = np.sum(W08 * r ** 2 * H)
    ratio_1 = rows[0.8][0] / (eight_pi_Aq * q_const)
    check("T2 常数替身（j2=1）使 S1 FAIL", abs(ratio_1 - 1.0) > 0.01,
          f"常数期望下比值={ratio_1:.6f}（即第 1002 号的旧口径）")

    print(f"\n判据结果：{6 - len(FAIL)}/6 通过" + ("" if not FAIL else f"，FAIL={FAIL}"))
    return FAIL


if __name__ == "__main__":
    main()
