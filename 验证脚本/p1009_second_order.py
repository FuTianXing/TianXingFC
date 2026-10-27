#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1009 号：二阶修正——波作自身下一阶的源。

一阶：Box h1 + 6 h1 / r^2 = S1，S1 = 8 pi Aq sin(w t) W(r)
二阶：Box h2 + 6 h2 / r^2 = S2，S2 = c2 w^2 h1^2（单向耦合，微扰展开的定义）
判二次谐波的出现、平方标度、静态部不辐射与二阶场的推迟。
设计与理论期望见
内部草稿/判据设计-二阶修正：波作自身下一阶的源，二次谐波与静态部不辐射（第1009号）.md

G1b 第十三轮在直角坐标下判"常数部装配不上"，本轮在球对称下判"常数部不辐射"。
"""
import numpy as np

H = 0.1
R_MAX = 200.0
DT = 0.025
TMAX = 180.0
T_WIN = (120.0, 175.0)
OM = 0.5
W0 = 2 * OM
MU = 0.25
MTOT = 1.0
C2 = 0.1
PROBES = [40.0, 60.0, 80.0, 100.0]
FAIL = []


def profile():
    return (np.arange(int(R_MAX / H)) + 0.5) * H


def w3(r, sig=0.8):
    return (2 * np.pi * sig ** 2) ** -1.5 * np.exp(-r ** 2 / (2 * sig ** 2))


def lap7(v, r, h):
    n = v.size
    h2 = h * h
    out = np.zeros(n)
    out[1:-1] = (v[2:] - 2 * v[1:-1] + v[:-2]) / h2
    out[0] = (v[1] - 3 * v[0]) / h2
    out[-1] = (2 * v[-2] - 2 * v[-1]) / h2
    return out


def run(amp_scale=1.0, c2=C2, src2_mode="quad", r_max2=None):
    r = profile()
    n = r.size
    geo = 6.0 / r ** 2
    W = w3(r)
    a = (MTOT / OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * MU * a ** 2 * OM ** 2 * amp_scale
    mask2 = np.ones(n) if r_max2 is None else (r < r_max2).astype(float)
    ipr = np.array([int(np.argmin(np.abs(r - p))) for p in PROBES])
    nsteps = int(TMAX / DT)
    r1v = np.zeros((len(PROBES), nsteps))
    r2v = np.zeros_like(r1v)
    v1a = np.zeros(n)
    v1b = np.zeros(n)
    v2a = np.zeros(n)
    v2b = np.zeros(n)
    for k in range(nsteps):
        tk = (k + 1) * DT
        src1 = r * (8 * np.pi * Aq * np.sin(W0 * tk) * W)
        a1 = lap7(v1b, r, H) - geo * v1b + src1
        v1n = 2 * v1b - v1a + DT ** 2 * a1
        h1 = v1b / r
        if src2_mode == "quad":
            s2 = c2 * W0 ** 2 * h1 ** 2 * mask2
        else:                       # static：空间分布固定、不随 t 变
            s2 = c2 * W0 ** 2 * 0.25 * W * mask2
        a2 = lap7(v2b, r, H) - geo * v2b + r * s2
        v2n = 2 * v2b - v2a + DT ** 2 * a2
        v1a, v1b = v1b, v1n
        v2a, v2b = v2b, v2n
        r1v[:, k] = v1b[ipr]
        r2v[:, k] = v2b[ipr]
    return dict(t=(np.arange(nsteps) + 1) * DT, v1=r1v, v2=r2v, Aq=Aq)


def win(res):
    t = res["t"]
    return (t >= T_WIN[0]) & (t <= T_WIN[1])


def amp_at(res, i, field=1, freq=1):
    """在指定场上取指定频点的振幅：field=1 一阶、2 二阶；freq=1 取 w、2 取 2w。"""
    m = win(res)
    t = res["t"][m]
    s = (res["v1"] if field == 1 else res["v2"])[i, m]
    M = np.column_stack([np.cos(W0 * t), np.sin(W0 * t),
                         np.cos(2 * W0 * t), np.sin(2 * W0 * t),
                         np.ones_like(t)])
    c, *_ = np.linalg.lstsq(M, s, rcond=None)
    return np.hypot(c[2], c[3]) if freq == 2 else np.hypot(c[0], c[1])


def h2_phase(res, i):
    m = win(res)
    t = res["t"][m]
    s = res["v2"][i, m]
    M = np.column_stack([np.cos(2 * W0 * t), np.sin(2 * W0 * t), np.ones_like(t)])
    c, *_ = np.linalg.lstsq(M, s, rcond=None)
    return np.arctan2(-c[1], c[0])


def delay2(res, i, j, dist):
    dphi = (h2_phase(res, i) - h2_phase(res, j)) % (2 * np.pi)
    ws = 2 * W0
    target = (ws * dist) % (2 * np.pi)
    diff = ((dphi - target + np.pi) % (2 * np.pi)) - np.pi
    return (ws * dist + diff) / ws


def check(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAIL.append(name)


def main():
    print("第 1009 号：二阶修正（波作自身下一阶的源）")
    base = run()
    A1 = amp_at(base, 0, field=1, freq=1)
    A2 = amp_at(base, 0, field=2, freq=2)
    print(f"  装置：Aq={base['Aq']:.6f}  c2={C2}  w={W0}  窗口={T_WIN}")
    print(f"    r=40: A1(w)={A1:.6e}  A2(2w)={A2:.6e}  比值={A2 / A1:.6e}")

    check("S1 二次谐波出现", A2 / A1 > 1e-3,
          f"A(2w)/A(w)={A2 / A1:.4e}（阈值 1e-3）")

    dbl = run(amp_scale=2.0)
    a1d = amp_at(dbl, 0, field=1, freq=1)
    a2d = amp_at(dbl, 0, field=2, freq=2)
    pred2 = 4.0
    got2 = a2d / A2
    check("S2 二次谐波按 Aq^2 标度", abs(got2 / pred2 - 1.0) < 0.05,
          f"Aq 加倍后 A(2w) 变 {got2:.4f} 倍（期望 4），A(w) 变 {a1d / A1:.4f} 倍（期望 2）")

    st = run(src2_mode="static")
    st1 = amp_at(st, 0, field=2, freq=1)
    st2 = amp_at(st, 0, field=2, freq=2)
    check("S3 静态源不辐射", max(st1, st2) < 1e-8 * A1,
          f"静态源档二阶场的 A(w)={st1:.3e}  A(2w)={st2:.3e}"
          f"（阈值 {1e-8 * A1:.2e}，参照一阶 {A1:.3e}）")

    z = run(c2=0.0)
    z2 = amp_at(z, 0, field=2, freq=2)
    check("S4 耦合系数替身（c2=0）", z2 < 1e-12 * A1,
          f"c2=0 档 A(2w)={z2:.3e}（阈值 {1e-12 * A1:.2e}）")

    dly = delay2(base, 0, 3, 60.0)
    check("S5 二阶场推迟等于距离", abs(dly - 60.0) / 60.0 < 0.02,
          f"2w 分量相位延迟={dly:.4f}（期望 60），相对偏差={abs(dly - 60) / 60:.5f}")

    print("  读数（不作判据）：")
    near = run(r_max2=10.0)
    a_near = amp_at(near, 0, field=2, freq=2)
    print(f"    二阶源限制在 r<10 时 A(2w)={a_near:.4e}，占全源 {a_near / A2:.4f}"
          f"（h^2 正比 1/r^2，对数权重给近场份额的理论量级 0.43）")
    print(f"    二阶/一阶幅度比={A2 / A1:.4e}（c2={C2}，分级成立）")

    print("  替身检验：")
    check("T1 耦合系数替身使 S1 FAIL（同 S4）", z2 / A1 < 1e-3,
          f"c2=0 档二阶/一阶={z2 / A1:.3e}")

    print(f"\n判据结果：{5 - len(FAIL)}/5 通过" + ("" if not FAIL else f"，FAIL={FAIL}"))
    return FAIL


if __name__ == "__main__":
    main()
