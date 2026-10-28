#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1031 号：三模分离——m=0 的多阶混合与 m=4 的单阶，份额测回。

第 1027 号把 2.5D 底座验通了（角向本征 1%、一维退化二阶收敛）。本轮第一次
真正使用它：拿同一个 theta 源 sin^4 t，喂给两个不同的 phi 模。

关键的结构事实：sin^4 t 是 m=4 的精确本征函数（P_4^4 = 105 sin^4 t），却对
m=0 混合了 L=0,2,4 三阶。所以

  m=0 档：源是三个本征函数的叠加，远场应按 c_L0 * int j_L 分配
  m=4 档：源是单一本征函数，远场纯 L=4，按 int j_4 传播

这两档合起来就是第 1023 号"二阶源分两块"的装置实现：M=0 一块与 M=±4 一块。
一维装置只能跑前一块（它没有 phi），2.5D 能同时跑，故第 1023 号漏掉的
三分之一第一次可测。

纸笔（薄壳 a=2.2、w_s=1、源幅 8 pi Aq 两者相同，M=±4 的系数是一半）：
  远场份额 E4 = |a_4|^2 / sum_L |a_L|^2 = (1/4) j_4^2 / sum_L c_L0^2 j_L^2
  c_L0 取第 1023 号：+0.28209479、-0.18022375、+0.04029926

判据 E1 至 E5。设计与理论期望见
内部草稿/判据设计-三模分离：m=0的多阶混合与m=4的单阶，份额测回（第1031号）.md
"""
import numpy as np
from scipy.special import spherical_jn, lpmv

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
A_SRC = 2.2
SHELL_W = 0.25
C00 = 1.0 / np.sqrt(4 * np.pi)
C20 = -(2.0 / 7.0) * np.sqrt(5.0 / (4 * np.pi))
C40 = 1.0 / (7.0 * np.sqrt(4 * np.pi))
FAIL = []


def make_grid(nth):
    th = (np.arange(nth) + 0.5) * (np.pi / nth)
    dth = np.pi / nth
    return th, dth, np.sin(th), np.sin(th + dth / 2), np.sin(th - dth / 2)


def ang_op(u, m, g):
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


def shell(r, a, width=SHELL_W):
    return (4 * np.pi * a ** 2) ** -1 * (2 * np.pi * width ** 2) ** -0.5 \
        * np.exp(-(r - a) ** 2 / (2 * width ** 2))


def run_m(g, m, a_src=A_SRC, r_start=0.0, bnd="zero"):
    """2.5D：同一 theta 源 sin^4 t 喂给 phi 模 m。

    m!=0 时 m^2/sin^2 t 在内边界被 1/r^2 放大，角向 CFL 要求 dt<r_0 dtheta，
    r_0=0.05 处对 m=4 不可行（比 9.4）。故 m=4 用 r_start=1.0 截断，并以
    解析 Robin 条件 u ~ r^5 接上（m=4 的近场解是纯 l=4，u ∝ r^5）。
    """
    th, dth, STH, SP, SM = g
    nth = th.size
    r = r_start + (np.arange(NR) + 0.5) * H
    h2 = H * H
    a_k = (MTOT / OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * MU * a_k ** 2 * OM ** 2
    W = shell(r, a_src)
    F = np.sin(th) ** 4
    ipr = int(np.argmin(np.abs(r - R_PROBE)))
    nsteps = int(TMAX / DT)
    rec = np.zeros((nsteps, nth))
    u0 = np.zeros((NR, nth))
    u1 = np.zeros((NR, nth))
    inv_r2 = 1.0 / r ** 2
    robin = (r[0] / (r[0] + H)) ** 5 if bnd == "r5" else 0.0
    for k in range(nsteps):
        tk = (k + 1) * DT
        lapr = np.empty_like(u1)
        lapr[1:-1] = (u1[2:] - 2 * u1[1:-1] + u1[:-2]) / h2
        lapr[0] = (u1[1] - 3 * u1[0]) / h2
        lapr[-1] = (2 * u1[-2] - 2 * u1[-1]) / h2
        ang = ang_op(u1, m, g) * inv_r2[:, None]
        src = (r[:, None] * (8 * np.pi * Aq * np.sin(W0 * tk) * W[:, None])) \
            * F[None, :]
        u2 = 2 * u1 - u0 + DT ** 2 * (lapr + ang + src)
        if bnd == "r5":
            u2[0] = robin * u2[1]
        u0, u1 = u1, u2
        rec[k] = u1[ipr]
    t = (np.arange(nsteps) + 1) * DT
    return t, rec, Aq, W, r


def amp_profile(t, U):
    """每个 theta 点的带符号振幅：先剥掉传播相位 w*r，再取实部。

    直接取最小二乘的 sin 分量会带上 e^{i w r} 的因子（w*r=40 时 cos40<0），
    而各阶的近场相位修正不同，符号就会假性分道。写成 u=C cos wt + D sin wt，
    行波 Ae^{i(wt-wr)} 给 z=C+iD=Ae^{iwr}，故 Re(z e^{-iwr})=A 带正确符号。
    """
    msk = (t >= T_WIN[0]) & (t <= T_WIN[1])
    tt = t[msk]
    UU = U[msk]
    M = np.column_stack([np.cos(W0 * tt), np.sin(W0 * tt), np.ones_like(tt)])
    coef, *_ = np.linalg.lstsq(M, UU, rcond=None)
    z = coef[0] + 1j * coef[1]
    return np.real(z * np.exp(-1j * W0 * R_PROBE))


def run_1d(ell, a_src=A_SRC):
    """一维装置（第 1016/1027 号），同源，作符号对照。"""
    r = (np.arange(NR) + 0.5) * H
    n = r.size
    h2 = H * H
    geo = ell * (ell + 1.0) / r ** 2
    a_k = (MTOT / OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * MU * a_k ** 2 * OM ** 2
    W = shell(r, a_src)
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
    return amp_profile(t, rec[:, None])[0]


def proj(v, basis, w):
    return np.sum(v * basis * w) / np.sum(basis ** 2 * w)


def chk(x):
    return np.isfinite(x)


def main():
    print("第 1031 号：三模分离（m=0 多阶混合 / m=4 单阶 / 份额测回）")
    g = make_grid(NTH)
    th, dth = g[0], g[1]
    w = dth * np.sin(th)
    a_k = (MTOT / OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * MU * a_k ** 2 * OM ** 2
    print("NTH=%d, a_src=%.1f, w_s=%.2f, Aq=%.4f" % (NTH, A_SRC, W0, Aq))

    t0, r0, Aq0, W0_, r0_ = run_m(g, 0, r_start=0.0, bnd="zero")
    A0 = amp_profile(t0, r0)
    t4, r4, Aq4, W4, r4_ = run_m(g, 4, r_start=0.5, bnd="r5")
    A4 = amp_profile(t4, r4)
    if not (chk(A0).all() and chk(A4).all()):
        print("  非有限值，终止")
        return

    print("\n[E1] m=0 档的三阶分解：a_L 对 c_L0 * j_L")
    print("  A0 剖面: 极点=%.4e  1/4=%.4e  赤道=%.4e"
          % (A0[0], A0[NTH // 4], A0[NTH // 2]))
    print("  一维对照（同源，纯 L）: l0=%+.4e  l2=%+.4e  l4=%+.4e"
          % (run_1d(0), run_1d(2), run_1d(4)))
    Yb = [np.sqrt((2 * L + 1) / (4 * np.pi)) * lpmv(0, L, np.cos(th))
          for L in [0, 2, 4]]
    aL = [proj(A0, Yb[i], w) for i in range(3)]
    jl = [spherical_jn(L, W0 * A_SRC) for L in [0, 2, 4]]
    print("  幅度: L0=%+.6e  L2=%+.6e  L4=%+.6e" % tuple(aL))
    c = [C00, C20, C40]
    pred = [c[i] * jl[i] for i in range(3)]
    ratio_obs = aL[1] / aL[0]
    ratio_pred = pred[1] / pred[0]
    d20 = abs(ratio_obs / ratio_pred - 1.0)
    print("  a2/a0 = %+.6f，解析 %+.6f，偏差 %.4f（限 0.10）"
          % (ratio_obs, ratio_pred, d20))
    ratio_obs4 = aL[2] / aL[0]
    ratio_pred4 = pred[2] / pred[0]
    d40 = abs(ratio_obs4 / ratio_pred4 - 1.0)
    print("  a4/a0 = %+.6e，解析 %+.6e，偏差 %.4f（限 0.25）"
          % (ratio_obs4, ratio_pred4, d40))
    if d20 > 0.10 or d40 > 0.25:
        FAIL.append("E1")
        print("  E1 FAIL：多阶混合不符")
    else:
        print("  E1 PASS")

    print("\n[E2] m=4 档应为纯 L=4（L0、L2 相对份额 <5%）")
    b0 = proj(A4, Yb[0], w)
    b2 = proj(A4, Yb[2], w)
    b4 = proj(A4, Yb[2] * 0 + np.sin(th) ** 4, w)
    rel = max(abs(b0), abs(b2)) / abs(b4)
    print("  L0=%+.3e  L2=%+.3e  sin4=%+.6e  相对 %.3e"
          % (b0, b2, b4, rel))
    if rel > 0.05:
        FAIL.append("E2")
        print("  E2 FAIL：不是单阶")
    else:
        print("  E2 PASS")

    print("\n[E3] 远场份额：|a4|^2 / sum|aL|^2 对解析（限 20%）")
    E_obs = b4 ** 2 / np.sum(np.array(aL) ** 2)
    E_pred = 0.25 * jl[2] ** 2 / np.sum((np.array(c) * np.array(jl)) ** 2)
    d4 = abs(E_obs / E_pred - 1.0)
    print("  实测 %.6e，解析 %.6e，偏差 %.4f" % (E_obs, E_pred, d4))
    if not chk(E_obs) or d4 > 0.20:
        FAIL.append("E3")
        print("  E3 FAIL：份额不符")
    else:
        print("  E3 PASS：第 1023 号漏掉的那一块被装置测回")

    print("\n[E4] 恒真检验：把 j_L 全当 1（忽略径向权重）")
    ratio_flat = c[1] / c[0]
    d_flat = abs(ratio_obs / ratio_flat - 1.0)
    print("  a2/a0 = %+.6f，去权重预期 %+.6f，偏差 %.4f（要求 > 0.30）"
          % (ratio_obs, ratio_flat, d_flat))
    if d_flat <= 0.30:
        FAIL.append("E4")
        print("  E4 FAIL：替身不偏离，E1 对径向权重不敏感")
    else:
        print("  E4 PASS：去掉 j_L 权重大幅偏离，E2 有内容")

    print("\n判据 %d/4" % (4 - len(FAIL)) + ("，FAIL: %s" % FAIL if FAIL else ""))


if __name__ == "__main__":
    main()
