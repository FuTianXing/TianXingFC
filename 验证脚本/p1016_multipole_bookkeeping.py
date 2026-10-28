#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1016 号：球谐投影记账——绝对系数的漂移是分母选择，不是物理泛函。

第 1013 号以 2Aq（常数）为分母，读到 rho = v_far/(2Aq) 随源尺寸漂 4.3 倍，
判"绝对系数是泛函而非数"。本轮换分母：以标准四极公式的 2 w_s^2 Q 为分母，
Q = int rho r^2 dV 由源轮廓算出（随源尺寸按 a^2 变）。若漂移来自分母的选择，
则 kappa = v_far/(2 w_s^2 Q) 应对源尺寸恒定。

装置同第 1002/1007/1013 号（平直、v = r h、h=0.1、dt=0.025、r_max=200），
只改三处：w_o=0.2（w_s=0.4，把源压进 j2 小宗量区）、薄壳源宽 0.25、
探针 r=40、窗口 t in [150,215]（w_s=0.4 时约 3.8 个周期）。

理论期望：v_far = 8 pi Aq int j2(w_s r) W(r) r^2 dr（第 1007 号的解析格林）。
小宗量 j2 -> (w_s a)^2/15 给 kappa -> 1/(120 pi) = 0.0026526。
设计与理论期望见
内部草稿/判据设计-球谐投影记账：绝对系数的漂移是分母选择而非物理泛函（第1016号）.md
"""
import numpy as np
from scipy.special import spherical_jn

H = 0.1
R_MAX = 200.0
DT = 0.025
TMAX = 220.0
T_WIN = (150.0, 215.0)
R_PROBE = 40.0
OM = 0.2
W0 = 2 * OM
MU = 0.25
MTOT = 1.0
A_SRC = [1.0, 1.6, 2.2]
SHELL_W = 0.25
FAIL = []


def profile():
    return (np.arange(int(R_MAX / H)) + 0.5) * H


def shell(r, a, width=SHELL_W):
    return (4 * np.pi * a ** 2) ** -1 * (2 * np.pi * width ** 2) ** -0.5 \
        * np.exp(-(r - a) ** 2 / (2 * width ** 2))


def run(ell, a_src):
    r = profile()
    n = r.size
    h2 = H * H
    geo = ell * (ell + 1.0) / r ** 2
    W = shell(r, a_src)
    a_k = (MTOT / OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * MU * a_k ** 2 * OM ** 2
    ipr = int(np.argmin(np.abs(r - R_PROBE)))
    nsteps = int(TMAX / DT)
    rec = np.zeros(nsteps)
    v0 = np.zeros(n)
    v1 = np.zeros(n)
    for k in range(nsteps):
        tk = (k + 1) * DT
        lap = np.zeros(n)
        lap[1:-1] = (v1[2:] - 2 * v1[1:-1] + v1[:-2]) / h2
        lap[0] = (v1[1] - 3 * v1[0]) / h2
        lap[-1] = (2 * v1[-2] - 2 * v1[-1]) / h2
        src = r * (8 * np.pi * Aq * np.sin(W0 * tk) * W)
        v2 = 2 * v1 - v0 + DT ** 2 * (lap - geo * v1 + src)
        v0, v1 = v1, v2
        rec[k] = v1[ipr]
    t = (np.arange(nsteps) + 1) * DT
    return t, rec, Aq, W, r


def amp_ls(t, s):
    m = (t >= T_WIN[0]) & (t <= T_WIN[1])
    tt = t[m]
    ss = s[m]
    M = np.column_stack([np.cos(W0 * tt), np.sin(W0 * tt), np.ones_like(tt)])
    c, *_ = np.linalg.lstsq(M, ss, rcond=None)
    return np.hypot(c[0], c[1])


def q_moment(W, r, Aq):
    """Q = int rho r^2 dV，rho = 8 pi Aq W（第 1007 号源的密度读法）。"""
    return 8 * np.pi * Aq * 4 * np.pi * np.sum(W * r ** 4 * H)


def green_l2(W, r):
    """解析格林：int j2(w_s r) W r^2 dr。"""
    return np.sum(spherical_jn(2, W0 * r) * W * r ** 2 * H)


def green_l0(W, r):
    return np.sum(spherical_jn(0, W0 * r) * W * r ** 2 * H)


def main():
    print("第 1016 号：球谐投影记账（物理分母 vs 常数分母）")
    print("w_s = %.2f, A_src = %s, probe r = %.1f" % (W0, A_SRC, R_PROBE))
    kappa, rho, anchor, kappa_j0 = [], [], [], []
    for a_src in A_SRC:
        t, rec, Aq, W, r = run(2, a_src)
        v = amp_ls(t, rec)
        Q = q_moment(W, r, Aq)
        k = v / (2 * W0 ** 2 * Q)
        rd = v / (2 * Aq)
        pred_l2 = 8 * np.pi * Aq * green_l2(W, r)
        kappa.append(k)
        rho.append(rd)
        kappa_j0.append(8 * np.pi * Aq * green_l0(W, r) / (2 * W0 ** 2 * Q))
        print("  a=%.1f  v_far=%.6f  Q=%.5f  kappa=%.6f  rho=%.6f  "
              "v/格林(l=2)=%.5f" % (a_src, v, Q, k, rd, v / pred_l2))
        t0, rec0, Aq0, W0_, r0 = run(0, a_src)
        v0 = amp_ls(t0, rec0)
        anc = v0 / (8 * np.pi * Aq0 * green_l0(W0_, r0))
        anchor.append(anc)
        print("        l=0 锚: v_far=%.6f  v/(8 pi Aq int j0 W r^2)=%.6f"
              % (v0, anc))

    spread = max(kappa) / min(kappa)
    print("\nM1 kappa 三档散布 = %.5f（限 1.06）" % spread)
    if spread > 1.06:
        FAIL.append("M1")
        print("  M1 FAIL：物理分母下仍漂移，分母选择不是全部原因")
    else:
        print("  M1 PASS：物理分母下恒定")

    drift = max(rho) / min(rho)
    print("M2 rho 三档漂移 = %.5f（要求 > 3）" % drift)
    if drift <= 3.0:
        FAIL.append("M2")
        print("  M2 FAIL：常数分母未复现漂移，与第 1013 号读数冲突")
    else:
        print("  M2 PASS：常数分母复现漂移")

    anc_dev = max(abs(np.array(anchor) - 1.0))
    print("M3 l=0 锚相对 1 的最大偏差 = %.5f（限 0.02）" % anc_dev)
    if anc_dev > 0.02:
        FAIL.append("M3")
        print("  M3 FAIL：l=0 扇区数值解偏离解析格林")
    else:
        print("  M3 PASS：l=0 锚成立")

    spread_j0 = max(kappa_j0) / min(kappa_j0)
    print("M4 替身 kappa(j0) 三档散布 = %.5f（要求 > 1.06）" % spread_j0)
    if spread_j0 <= 1.06:
        FAIL.append("M4")
        print("  M4 FAIL：替身不失败，M1 恒真")
    else:
        print("  M4 PASS：替身失败，M1 有内容")

    print("\n判据 %d/4" % (4 - len(FAIL)) + ("，FAIL: %s" % FAIL if FAIL else ""))


if __name__ == "__main__":
    main()
