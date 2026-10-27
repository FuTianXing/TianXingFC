#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1013 号：源模型归一化——绝对系数不是数而是泛函。

读第 1007 号的同一批数值解，换一种读法：不以"8 pi Aq * int j2 W r^2"为参照
（那判的是数值 = 解析格林函数），而以标准四极公式的 2 Aq 为参照，看装置振幅
相对它是什么。
设计与理论期望见
内部草稿/判据设计-源模型归一化：绝对系数不是数而是泛函，及第1007号口径的更正（第1013号）.md
"""
import numpy as np
from scipy.special import spherical_jn

H = 0.1
R_MAX = 200.0
DT = 0.025
TMAX = 180.0
T_WIN = (120.0, 175.0)
OM = 0.5
W0 = 2 * OM
MU = 0.25
MTOT = 1.0
FAIL = []


def profile(h=H):
    return (np.arange(int(R_MAX / h)) + 0.5) * h


def gauss(r, sig):
    return (2 * np.pi * sig ** 2) ** -1.5 * np.exp(-r ** 2 / (2 * sig ** 2))


def shell(r, a, width=0.15):
    return (4 * np.pi * a ** 2) ** -1 * (2 * np.pi * width ** 2) ** -0.5 \
        * np.exp(-(r - a) ** 2 / (2 * width ** 2))


def run(W):
    r = profile()
    n = r.size
    h2 = H * H
    geo = 6.0 / r ** 2
    a = (MTOT / OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * MU * a ** 2 * OM ** 2
    ipr = int(np.argmin(np.abs(r - 40.0)))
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
    return t, rec, Aq


def amp_ls(t, s):
    m = (t >= T_WIN[0]) & (t <= T_WIN[1])
    tt = t[m]
    ss = s[m]
    M = np.column_stack([np.cos(W0 * tt), np.sin(W0 * tt), np.ones_like(tt)])
    c, *_ = np.linalg.lstsq(M, ss, rcond=None)
    return np.hypot(c[0], c[1])


def rho_of(W, h=H):
    t, s, Aq = run(W)
    v = amp_ls(t, s)
    return v / (2 * Aq), v, Aq


def check(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAIL.append(name)


def main():
    r = profile()
    print("第 1013 号：源模型归一化（绝对系数是泛函）")
    print(f"  装置：H={H} DT={DT} 窗口={T_WIN} w={W0}")
    Aq = (lambda: run(gauss(r, 0.8))[2])()
    print(f"  标准四极公式的参照 2Aq = {2 * Aq:.6f}（常数，与源尺寸无关）")

    rd = {}
    for a in (0.5, 1.0, 2.0, 3.0, 4.0):
        W = shell(r, a)
        rho, v, _ = rho_of(W)
        j2 = spherical_jn(2, W0 * a)
        rd[a] = (rho, v, j2)
        print(f"    薄壳 a={a:.1f}: v_far={v:.6e}  rho={rho:.6f}  j2(w a)={j2:.6f}"
              f"  rho/j2={rho / j2:.4f}")

    four = [1.0, 2.0, 3.0, 4.0]
    vals = [rd[a][0] for a in four]
    ratio_span = max(vals) / min(vals)
    check("S1 比值随源尺寸变", ratio_span > 3.0,
          f"rho 从 {min(vals):.4f} 到 {max(vals):.4f}，max/min={ratio_span:.4f}（阈值 3）")

    devs = {a: abs(rd[a][0] / rd[a][2] - 1.0) for a in four}
    ok2 = all(devs[a] < (0.15 if a == 1.0 else 0.03) for a in four)
    check("S2 变化律为 j2", ok2,
          "四档 rho/j2 偏差=" + "、".join(f"a={a:.0f}:{devs[a]:.4f}" for a in four)
          + "（容差 a=1 取 15%，其余 3%）")

    sg = (0.4, 0.6, 0.8, 1.0)
    dev3 = []
    for s in sg:
        W = gauss(r, s)
        rho, v, _ = rho_of(W)
        q = np.sum(spherical_jn(2, W0 * r) * W * r ** 2 * H)
        dev3.append(abs(rho / (4 * np.pi * q) - 1.0))
        print(f"    高斯 sig={s:.1f}: v_far={v:.6e}  rho={rho:.6f}  4pi q={4 * np.pi * q:.6f}")
    check("S3 高斯源同律", max(dev3) < 0.02,
          f"四档最大偏差={max(dev3):.6f}（容差 2%）")

    check("S4 点源极限失效", rd[0.5][0] < rd[1.0][0],
          f"a=0.5 的 rho={rd[0.5][0]:.6f} < a=1 的 rho={rd[1.0][0]:.6f}"
          f"（j2 按 (w a)^2 趋零，而标准公式给常数）")

    print("  替身检验：")
    mean4 = np.mean(vals)
    spread_const = (max(vals) - min(vals)) / mean4
    check("T1 标准公式替身（把 rho 当常数）FAIL", spread_const > 0.7,
          f"四档 rho 相对散布={spread_const:.4f}（若把标准公式直接套用，闭合度应恒 1）")

    dev1 = {a: abs(rd[a][0] / spherical_jn(1, W0 * a) - 1.0) for a in four
            if abs(spherical_jn(1, W0 * a)) > 1e-3}
    ok_t2 = any(dev1[a] > 0.10 for a in dev1)
    check("T2 j1 替身使 S2 FAIL", ok_t2,
          "以 j1 为参照的偏差=" + "、".join(f"a={a:.0f}:{dev1[a]:.3f}" for a in dev1))

    print(f"\n判据结果：{5 - len(FAIL)}/5 通过" + ("" if not FAIL else f"，FAIL={FAIL}"))
    return FAIL


if __name__ == "__main__":
    main()
