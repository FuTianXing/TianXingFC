#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1018 号：双星角向——m=2 构型的换算因子与两分量圆偏振。

第 1017 号只算了 m=0（轴对称）源，换算因子 2sqrt(5 pi)/15 = 0.5284。
双星是 m=±2 的转动源，角向矩结构完全不同，换算因子也不同。本轮把它算死，
并判"单分量给线偏振、两分量合成给圆偏振"。

纸笔结果（实组合 Y22^c = sqrt(15/16 pi) sin^2 t cos2p，观测沿 z）：

  A_ij = int Y22^c x_i x_j dOmega = diag(a, -a, 0),  a = 2 sqrt(15 pi)/15 = 0.915291
  TT 投影（沿 z）：(LQ)_xx = Q_xx, (LQ)_xy = 0
  故 v_std = 2 w_s^2 |Q_xx|,  v_dev/v_std -> sqrt(pi/15) = 0.457646

  两模对照：A_xy^(sin) = A_xx^(cos)（等幅），相位差 pi/2 -> 圆偏振
  两行表：m=0 给 2sqrt(5pi)/15 = 0.528444，m=2 给 sqrt(pi/15) = 0.457646，
  两者之比 2/sqrt(3) = 1.154701

二阶源的角向分解（接第 1009 号）：(Y20)^2 = c0 Y00 + c2 Y20 + c4 Y40，
  c0 = 1/sqrt(4pi)，c2 = (2/7) sqrt(5/4pi)，c4 = 6/(7 sqrt(4pi))

判据 B1、B1b、B2、B3、B4、B5。装置沿用第 1016/1017 号。
设计与理论期望见
内部草稿/判据设计-双星角向：m=2 换算因子与两分量圆偏振（第1018号）.md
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


def ang_l2(mode="cos", n_theta=160, n_phi=320):
    """m=2 实组合的角向矩：mode='cos' 取 cos2p，'sin' 取 sin2p。"""
    x, w = np.polynomial.legendre.leggauss(n_theta)
    ct = x
    st = np.sqrt(1.0 - ct ** 2)
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    dphi = 2 * np.pi / n_phi
    f = np.cos(2 * phi) if mode == "cos" else np.sin(2 * phi)
    cp = np.cos(phi)
    sp = np.sin(phi)
    pref = np.sqrt(15.0 / (16.0 * np.pi)) * st ** 2
    sxx = st[:, None] ** 2 * cp[None, :] ** 2
    syy = st[:, None] ** 2 * sp[None, :] ** 2
    szz = ct[:, None] ** 2 * np.ones((1, n_phi))
    sxy = st[:, None] ** 2 * cp[None, :] * sp[None, :]
    wgt = (pref[:, None] * f[None, :]) * w[:, None] * dphi
    return tuple(np.sum(wgt * S) for S in (sxx, syy, szz, sxy))


def c_L_numeric(L, n_theta=200, n_phi=200):
    """(Y20)^2 的三阶展开系数 c_L = int (Y20)^2 YL0 dOmega。"""
    x, w = np.polynomial.legendre.leggauss(n_theta)
    ct = x
    y20 = np.sqrt(5.0 / (4 * np.pi)) * (3.0 * ct ** 2 - 1.0) / 2.0
    pl = np.polynomial.legendre.Legendre.basis(L)(ct)
    yl0 = np.sqrt((2 * L + 1) / (4 * np.pi)) * pl
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    dphi = 2 * np.pi / n_phi
    return np.sum(y20 ** 2 * yl0 * w) * (2 * np.pi)


def main():
    print("第 1018 号：双星角向（m=2 换算因子与两分量圆偏振）")
    print("w_s = %.2f, A_src = %s, 观测沿 z 轴, 源角向 Y22^c" % (W0, A_SRC))
    Qc = ang_l2("cos")
    Qs = ang_l2("sin")
    a_closed = 2.0 * np.sqrt(15.0 * np.pi) / 15.0
    print("\n[B1] m=2 角向矩结构")
    print("  cos 模: xx=%.8f  yy=%.8f  zz=%.3e  xy=%.3e" % Qc)
    print("  sin 模: xx=%.3e  yy=%.3e  zz=%.3e  xy=%.8f" % Qs)
    ok_struct = (abs(Qc[2]) < 1e-10 and abs(Qc[3]) < 1e-10
                 and abs(Qc[0] + Qc[1]) / abs(Qc[0]) < 1e-8
                 and abs(Qs[0]) < 1e-10 and abs(Qs[1]) < 1e-10)
    if not ok_struct:
        FAIL.append("B1")
        print("  B1 FAIL：结构不是 diag(a,-a,0)")
    else:
        print("  B1 PASS：A = diag(a,-a,0)，迹零")

    print("\n[B1b] 角向矩绝对值对闭式 2sqrt(15 pi)/15 = %.8f" % a_closed)
    dev_a = abs(abs(Qc[0]) / a_closed - 1.0)
    print("  数值 |xx| = %.8f，偏差 %.2e" % (abs(Qc[0]), dev_a))
    if dev_a > 0.02:
        FAIL.append("B1b")
        print("  B1b FAIL：角向矩与闭式不符")
    else:
        print("  B1b PASS")

    kappa_m2 = np.sqrt(np.pi / 15.0)
    print("\n[B2] m=2 换算因子 v_dev/v_std（限 0.07），闭式 %.6f" % kappa_m2)
    ratios = []
    for a_src in A_SRC:
        t, rec, Aq, W, r = run_l2(a_src)
        v_dev = amp_ls(t, rec)
        int_r4 = np.sum(W * r ** 4 * H)
        Qxx = -(2 * Aq) * int_r4 * Qc[0]
        v_std = 2 * W0 ** 2 * abs(Qxx)
        ratio = v_dev / v_std
        ratios.append(ratio)
        print("  a=%.1f  v_dev=%.6f  Q_xx=%.6f  v_std=%.6f  比值=%.6f"
              % (a_src, v_dev, Qxx, v_std, ratio))
    dev_r = max(abs(np.array(ratios) / kappa_m2 - 1.0))
    print("  三档对闭式的最大偏差 = %.4f" % dev_r)
    if dev_r > 0.07:
        FAIL.append("B2")
        print("  B2 FAIL：m=2 换算因子不符")
    else:
        print("  B2 PASS")

    print("\n[B3] 两分量：sin 模的 xy 分量应等于 cos 模的 xx（等幅 -> 圆偏振）")
    print("  A_xy^(sin) = %.8f   A_xx^(cos) = %.8f  相对差 %.2e"
          % (Qs[3], Qc[0], abs(Qs[3] / Qc[0] - 1.0)))
    hx_single = Qc[3]
    print("  单分量 h_x 的角向源 A_xy^(cos) = %.3e（应为零 -> 线偏振）" % hx_single)
    ok_pol = (abs(Qs[3] / Qc[0] - 1.0) < 0.01 and abs(hx_single) < 1e-10)
    if not ok_pol:
        FAIL.append("B3")
        print("  B3 FAIL：两分量不等幅或单分量有 x 偏振")
    else:
        print("  B3 PASS：单分量线偏振，两分量等幅 -> 圆偏振")

    print("\n[B4] 二阶源角向分解 (Y20)^2 的 c_L（限 1%），接第 1009 号")
    c_ref = [1.0 / np.sqrt(4 * np.pi),
             (2.0 / 7.0) * np.sqrt(5.0 / (4 * np.pi)),
             6.0 / (7.0 * np.sqrt(4 * np.pi))]
    dev_c = 0.0
    for i, L in enumerate([0, 2, 4]):
        num = c_L_numeric(L)
        d = abs(num / c_ref[i] - 1.0)
        dev_c = max(dev_c, d)
        print("  c_%d: 数值 %+.8f  闭式 %+.8f  偏差 %.2e" % (L, num, c_ref[i], d))
    if dev_c > 0.01:
        FAIL.append("B4")
        print("  B4 FAIL：三阶展开系数不符")
    else:
        print("  B4 PASS")

    print("\n[B5] 恒真检验：把 m=2 的角向矩换成 m=0 的（a0 = 0.52844）")
    a0 = 2.0 * np.sqrt(5.0 * np.pi) / 15.0
    t, rec, Aq, W, r = run_l2(A_SRC[0])
    v_dev = amp_ls(t, rec)
    int_r4 = np.sum(W * r ** 4 * H)
    Qxx0 = -(2 * Aq) * int_r4 * (-a0)
    v_std_fake = 2 * W0 ** 2 * abs(Qxx0)
    ratio_fake = v_dev / v_std_fake
    dev_fake = abs(ratio_fake / kappa_m2 - 1.0)
    print("  替身比值 = %.6f，对闭式偏差 = %.4f（要求 > 0.20）"
          % (ratio_fake, dev_fake))
    if dev_fake <= 0.20:
        FAIL.append("B5")
        print("  B5 FAIL：替身不偏离，B2 对构型不敏感")
    else:
        print("  B5 PASS：替身偏离 %.1f%%" % (100 * dev_fake))

    print("\n两行表：m=0 给 %.6f，m=2 给 %.6f，比值 %.6f"
          % (a0, kappa_m2, a0 / kappa_m2))
    print("\n判据 %d/6" % (6 - len(FAIL)) + ("，FAIL: %s" % FAIL if FAIL else ""))


if __name__ == "__main__":
    main()
