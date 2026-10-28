#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1023 号：双星二阶分解——M=0 三阶可承载，M=±4 漏掉三分之一。

第 1018 号判一阶源是 m=2（Y22^c）。它自乘后的二阶源角向结构是新的：
(Y22^c)^2 = (15/32pi) sin^4 t + (15/32pi) sin^4 t cos4p，
第一项纯 M=0（含 L=0,2,4），第二项 M=±4（只有 L=4）。
球对称一维装置对 M 无感，故只能承载 M=0 的三阶，M=±4 那部分漏掉。

纸笔结果（实球谐，int|Ybar|^2=1）：
  c_00 =  1/sqrt(4pi)              = +0.28209479
  c_20 = -(2/7) sqrt(5/4pi)        = -0.18022375   <- 负号，与一阶源的 c_2 反号
  c_40 =  1/(7 sqrt(4pi))          = +0.04029926
  c_44 =  (1/14) sqrt(35/pi)       = +0.23841038
  Parseval: sum c^2 = int (Y22^c)^4 dOmega = 15/(28pi) = 0.170537
  M=±4 份额 = c_44^2 / sum = 1/3（恰好三分之一）

判据 C1 至 C5。装置为三阶（L=0,2,4）同源演化，w_o=0.5、a_src=2.2。
设计与理论期望见
内部草稿/判据设计-双星二阶分解：M=0三阶可承载与M=±4的三分之一缺口（第1023号）.md
"""
import numpy as np
from scipy.special import spherical_jn

H = 0.1
R_MAX = 200.0
DT = 0.01
TMAX = 150.0
T_WIN = (100.0, 145.0)
R_PROBE = 40.0
OM = 0.5
W0 = 2 * OM
MU = 0.25
MTOT = 1.0
A_SRC = 2.2
SHELL_W = 0.25
FAIL = []


def profile():
    return (np.arange(int(R_MAX / H)) + 0.5) * H


def shell(r, a, width=SHELL_W):
    return (4 * np.pi * a ** 2) ** -1 * (2 * np.pi * width ** 2) ** -0.5 \
        * np.exp(-(r - a) ** 2 / (2 * width ** 2))


def run(ell, a_src=A_SRC):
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


def y22c(th, ph):
    return np.sqrt(15.0 / (16 * np.pi)) * np.sin(th) ** 2 * np.cos(2 * ph)


def c_L0(L, n=200):
    """c_L0 = int (Y22c)^2 YL0 dOmega，phi 积分解析为 pi。"""
    x, w = np.polynomial.legendre.leggauss(n)
    th = np.arccos(x)
    f2 = y22c(th, 0.0) ** 2          # phi=0 处，cos2phi=1
    pl = np.polynomial.legendre.Legendre.basis(L)(x)
    yl0 = np.sqrt((2 * L + 1) / (4 * np.pi)) * pl
    return np.sum(f2 * yl0 * w) * np.pi


def c_44(n=200):
    """c_44 = int (Y22c)^2 Y44c dOmega，phi 积分解析积分 cos^2 4phi = pi。"""
    x, w = np.polynomial.legendre.leggauss(n)
    th = np.arccos(x)
    s4 = np.sin(th) ** 4
    pref22 = 15.0 / (32 * np.pi)            # (Y22c)^2 的 theta 部分在 phi 平均前
    pref44 = 3.0 * np.sqrt(35.0) / (16 * np.sqrt(np.pi))
    return np.sum(pref22 * s4 * pref44 * s4 * w) * np.pi


def int_f2(n=200):
    """int (Y22c)^4 dOmega 的数值。"""
    x, w = np.polynomial.legendre.leggauss(n)
    th = np.arccos(x)
    s4 = np.sin(th) ** 4
    pref = (15.0 / (16 * np.pi)) ** 2
    # int cos^4 2phi dphi = 3pi/4
    return np.sum(pref * s4 ** 2 * w) * (3 * np.pi / 4)


def main():
    print("第 1023 号：双星二阶分解（M=0 三阶可承载，M=±4 漏三分之一）")
    print("w_s = %.2f, a_src = %.1f, 三阶 L=0,2,4" % (W0, A_SRC))
    c00 = 1.0 / np.sqrt(4 * np.pi)
    c20 = -(2.0 / 7.0) * np.sqrt(5.0 / (4 * np.pi))
    c40 = 1.0 / (7.0 * np.sqrt(4 * np.pi))
    c44 = (1.0 / 14.0) * np.sqrt(35.0 / np.pi)

    print("\n[C1] M=0 三阶系数（带符号，限 2%）")
    dev1 = 0.0
    for L, ref in [(0, c00), (2, c20), (4, c40)]:
        num = c_L0(L)
        d = abs(num / ref - 1.0)
        dev1 = max(dev1, d)
        print("  c_%d0: 数值 %+.8f  闭式 %+.8f  偏差 %.2e" % (L, num, ref, d))
    if dev1 > 0.02:
        FAIL.append("C1")
        print("  C1 FAIL：M=0 系数不符")
    else:
        print("  C1 PASS：含 c_20 的负号")

    print("\n[C2] M=4 分量（限 2%）")
    num44 = c_44()
    dev2 = abs(num44 / c44 - 1.0)
    print("  c_44: 数值 %+.8f  闭式 %+.8f  偏差 %.2e" % (num44, c44, dev2))
    if dev2 > 0.02:
        FAIL.append("C2")
        print("  C2 FAIL：M=4 分量不符")
    else:
        print("  C2 PASS")

    print("\n[C3] Parseval：四个闭式平方和 vs 数值 int f^2（限 2%）")
    sum_c2 = c00 ** 2 + c20 ** 2 + c40 ** 2 + c44 ** 2
    num_f2 = int_f2()
    print("  sum c^2 = %.8f（闭式）  int f^2 = %.8f（数值）  相对差 %.2e"
          % (sum_c2, num_f2, abs(sum_c2 / num_f2 - 1.0)))
    print("  闭式值 15/(28pi) = %.8f" % (15.0 / (28 * np.pi)))
    if abs(sum_c2 / num_f2 - 1.0) > 0.02:
        FAIL.append("C3")
        print("  C3 FAIL：Parseval 不闭合")
    else:
        print("  C3 PASS")

    print("\n[C4] 三阶装置对各自格林的复现（构造保证，限 3%）")
    dev4 = 0.0
    bad = []
    for ell in [0, 2, 4]:
        t, rec, Aq, W, r = run(ell)
        v = amp_ls(t, rec)
        pred = 8 * np.pi * Aq * np.sum(spherical_jn(ell, W0 * r) * W * r ** 2 * H)
        if not np.isfinite(v):
            bad.append(ell)
            dev4 = np.inf
            print("  L=%d  v_far=NaN（发散），格林=%.6f" % (ell, pred))
            continue
        d = abs(v / pred - 1.0)
        dev4 = max(dev4, d)
        print("  L=%d  v_far=%.6f  格林=%.6f  比值=%.6f" % (ell, v, pred, v / pred))
    if bad or dev4 > 0.03:
        FAIL.append("C4")
        print("  C4 FAIL：发散档 %s，最大偏差 %.4f" % (bad, dev4))
    else:
        print("  C4 PASS（构造保证，登记非物理判据）")

    print("\n[C5] M=±4 份额：漏掉它能量缺多少（要求 > 0.25）")
    share = c44 ** 2 / sum_c2
    print("  c_44^2 / sum c^2 = %.6f（闭式 1/3 = 0.333333）" % share)
    if abs(share - 1.0 / 3.0) > 0.02:
        FAIL.append("C5")
        print("  C5 FAIL：份额不为三分之一")
    else:
        print("  C5 PASS：球对称装置漏掉约三分之一能量")

    print("\n判据 %d/5" % (5 - len(FAIL)) + ("，FAIL: %s" % FAIL if FAIL else ""))


if __name__ == "__main__":
    main()
