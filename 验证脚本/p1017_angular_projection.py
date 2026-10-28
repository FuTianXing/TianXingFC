#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1017 号：角向投影——把装置的 l=2 径向解换算成标准四极振幅。

装置给 v_far = 8 pi Aq int j2(w_s r) W r^2 dr（第 1007 号），但 Aq 是"球谐投影
的幅值"，不是"四极矩"。两者之间隔一层角向积分与 TT 投影，本轮把它算死。

纸笔结果（取装置的自然角向约定：m=0、Y20 轴对称；观测沿 x 轴）：

  Q_ij = int rho r^2 x_i x_j dV,  rho = rho0(r) Y20,  rho0 = -2 Aq W
  Q_zz = -2 Q_xx,   Q_xx = (8 sqrt(5 pi)/15) Aq int W r^4 dr
  TT 投影后 h_+ 振幅 = 2 w_s^2 |Q^TT|/r,  Q^TT = 3 Q_xx/2
  故 v_std = 3 w_s^2 Q_xx

  点源极限：v_dev / v_std = sqrt(pi/5)/3 = 0.264220
  有限尺寸修正：v_dev / (0.264220 v_std) = j2(w_s a) / [(w_s a)^2/15]

判据 A1 至 A4，装置沿用第 1016 号（h=0.1、r_max=200、w_o=0.2、薄壳宽 0.25、
探针 r=40、窗口 [150,215]、A_src = 1.0/1.6/2.2）。
设计与理论期望见
内部草稿/判据设计-角向投影：装置振幅换算成标准四极振幅，与观测方向的锁定（第1017号）.md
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


def run_l2(a_src):
    """第 1016 号的同一装置，只跑 l=2。"""
    r = profile()
    n = r.size
    h2 = H * H
    geo = 6.0 / r ** 2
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


def gl_nodes(n):
    """Gauss-Legendre 节点与权重（-1,1），用于球面积分。"""
    x, w = np.polynomial.legendre.leggauss(n)
    return x, w


def ang_moments(n_theta=160, n_phi=160):
    """m=0、Y20 轴对称源的角向矩 int Y20 x_i x_j dOmega。"""
    x, w = gl_nodes(n_theta)
    ct = x
    st = np.sqrt(1.0 - ct ** 2)
    y20 = np.sqrt(5.0 / (4 * np.pi)) * (3.0 * ct ** 2 - 1.0) / 2.0
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    dphi = 2 * np.pi / n_phi
    cp = np.cos(phi)
    sp = np.sin(phi)
    sxx = st[:, None] ** 2 * cp[None, :] ** 2
    syy = st[:, None] ** 2 * sp[None, :] ** 2
    szz = (ct[:, None] ** 2) * np.ones((1, n_phi))
    sxy = st[:, None] ** 2 * cp[None, :] * sp[None, :]
    base = y20[:, None] * w[:, None] * dphi
    return (np.sum(base * sxx), np.sum(base * syy), np.sum(base * szz),
            np.sum(base * sxy))


def tt_project(Qxx, Qyy, Qzz, Qxy, axis):
    """对观测方向 axis 的 TT 投影，返回 |Q^TT| 的 + 分量。"""
    if axis == "x":
        # P = diag(0,1,1)：只有 yy、zz、yz 分量
        return Qyy - 0.5 * (Qyy + Qzz)
    if axis == "z":
        # P = diag(1,1,0)
        return Qxx - 0.5 * (Qxx + Qyy)
    raise ValueError(axis)


def main():
    print("第 1017 号：角向投影（装置振幅 -> 标准四极振幅）")
    print("w_s = %.2f, A_src = %s, 观测沿 x 轴, 源角向 Y20 (m=0)" % (W0, A_SRC))
    A = ang_moments()
    print("\n[A1] 角向矩 int Y20 x_i x_j dOmega（数值）")
    print("  xx=%.10f  yy=%.10f  zz=%.10f  xy=%.3e" % A)
    ratio_zz = A[2] / A[0]
    print("  Q_zz/Q_xx = %.10f（闭式 -2）" % ratio_zz)
    if abs(ratio_zz + 2.0) > 0.02:
        FAIL.append("A1")
        print("  A1 FAIL：无迹性不成立")
    else:
        print("  A1 PASS")

    pred_coef = 2.0 * np.sqrt(5.0 * np.pi) / 15.0
    print("  闭式 2 sqrt(5 pi)/15 = %.10f，数值 |xx| = %.10f"
          % (pred_coef, abs(A[0])))
    if abs(abs(A[0]) / pred_coef - 1.0) > 0.02:
        FAIL.append("A1b")
        print("  A1b FAIL：角向矩与闭式不符")
    else:
        print("  A1b PASS：角向矩对上闭式")

    kappa_lim = 2.0 * np.sqrt(5.0 * np.pi) / 15.0
    ratios = []
    print("\n[A2] 装置读数 vs 三维角向积分 + TT 投影")
    for a_src in A_SRC:
        t, rec, Aq, W, r = run_l2(a_src)
        v_dev = amp_ls(t, rec)
        int_r4 = np.sum(W * r ** 4 * H)
        Qxx = -(2 * Aq) * int_r4 * A[0]
        QTT = tt_project(Qxx, Qxx, -2 * Qxx, 0.0, "x")
        v_std = 2 * W0 ** 2 * abs(QTT)
        ratio = v_dev / v_std
        ratios.append(ratio)
        print("  a=%.1f  v_dev=%.6f  Q_xx=%.6f  v_std=%.6f  比值=%.6f"
              % (a_src, v_dev, Qxx, v_std, ratio))
    dev = max(abs(np.array(ratios) / kappa_lim - 1.0))
    print("  三档比值对 2sqrt(5pi)/15=%.6f 的最大偏差 = %.4f（限 0.07）"
          % (kappa_lim, dev))
    if dev > 0.07:
        FAIL.append("A2")
        print("  A2 FAIL：换算因子不符，角向账未对上")
    else:
        print("  A2 PASS：换算因子闭式成立")

    print("\n[A3] 观测方向锁定：m=0 源沿对称轴（z）的 TT 投影")
    QTT_z = tt_project(A[0], A[1], A[2], A[3], "z")
    print("  |Q^TT(沿 z)| = %.3e（应为零，因 Q_xx = Q_yy）" % abs(QTT_z))
    QTT_x = tt_project(A[0], A[1], A[2], A[3], "x")
    print("  |Q^TT(沿 x)| = %.6f（非零）" % abs(QTT_x))
    if abs(QTT_z) > 1e-12 or abs(QTT_x) < 1e-3:
        FAIL.append("A3")
        print("  A3 FAIL：方向依赖不成立")
    else:
        print("  A3 PASS：沿对称轴零辐射，横向有辐射")

    print("\n[A4] 恒真检验：去掉 TT 投影的 3/2 因子（用 Q_xx 而非 3Q_xx/2）")
    t, rec, Aq, W, r = run_l2(A_SRC[0])
    v_dev = amp_ls(t, rec)
    int_r4 = np.sum(W * r ** 4 * H)
    Qxx0 = -(2 * Aq) * int_r4 * A[0]
    v_std_fake = 2 * W0 ** 2 * abs(Qxx0)
    ratio_fake = v_dev / v_std_fake
    dev_fake = abs(ratio_fake / kappa_lim - 1.0)
    print("  比值 = %.6f，对闭式偏差 = %.4f（要求 > 0.30）" % (ratio_fake, dev_fake))
    if dev_fake <= 0.30:
        FAIL.append("A4")
        print("  A4 FAIL：替身不偏离，A2 恒真")
    else:
        print("  A4 PASS：替身偏离 %.1f%%，A2 有内容" % (100 * dev_fake))

    print("\n判据 %d/5" % (5 - len(FAIL)) + ("，FAIL: %s" % FAIL if FAIL else ""))


if __name__ == "__main__":
    main()
