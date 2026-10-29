#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1072 号：Phi 变量重做三模分离——内边界与阶无关。

第 1031 号判否（0/4）：u=r*Phi 变量的内边界 (v1-3v0)/h2 - l(l+1)/r0^2 v=0
对 v∝r^{l+1} 只在 l=2 精确（v0=v1/27），l=4 给 v0=v1/83 而精确是 1/243，
抬高 2.93 倍；多阶混合时该误差扭曲 L=4 的相位（偏 102°）并经离散非正交
泄漏到 L=2（a2/a0 偏 47%）。

本轮换回 Phi 变量。方程：
    Phi_tt = Phi_rr + (2/r) Phi_r + (1/r^2) A_m Phi + S
近场 Phi ∝ r^L，故 dPhi/dr → 0 对所有 L 精确成立，内边界统一为 Neumann
镜像（Phi_{-1}=Phi_1），阶依赖从边界条件里彻底去掉。

m=4 档仍需截断 r0=0.5（角向 CFL dt^2*m^2/(sin^2 t r0^2) 在 r0=0.05 处 >1），
但 Neumann 对 m=4 的近场 r^4 也是精确的，第 1031 号的 Robin 近似不再需要。

读数取 Phi(r_probe)*r_probe，即等效的 v = r*h。判据 F1 至 F4 与第 1031 号
E1 至 E4 同语义：
  F1  m=0 三阶分解，a_L/a_0 对 c_L0 j_L（薄壳 a=2.2、w_s=1）
  F2  m=4 档纯 L=4
  F3  远场份额 (1/4)j4^2 / sum c_L0^2 j_L^2
  F4  恒真检验（去 j_L 权重）
设计与理论期望见
内部草稿/判据设计-Phi变量三模分离：内边界与阶无关（第1072号）.md
"""
import numpy as np
from scipy.special import spherical_jn, lpmv

H = 0.1
NR = 800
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


def run_phi(g, m, a_src=A_SRC, r_start=0.0):
    """Phi 变量 2.5D：内边界 Neumann 镜像，与 L 无关。"""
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
    for k in range(nsteps):
        tk = (k + 1) * DT
        lapr = np.empty_like(u1)
        lapr[:, 1:-1] = (u1[:, 2:] - 2 * u1[:, 1:-1] + u1[:, :-2]) / h2
        lapr[:, 0] = 2 * (u1[:, 1] - u1[:, 0]) / h2
        lapr[:, -1] = 2 * (u1[:, -2] - u1[:, -1]) / h2
        pr = np.zeros_like(u1)
        pr[:, 1:-1] = (u1[:, 2:] - u1[:, :-2]) / (2 * H)
        ang = ang_op(u1, m, g) * inv_r2[:, None]
        src = (8 * np.pi * Aq * np.sin(W0 * tk) * W[:, None]) * F[None, :]
        u2 = 2 * u1 - u0 + DT ** 2 * (lapr + (2.0 / r)[:, None] * pr + ang + src)
        u0, u1 = u1, u2
        rec[k] = u1[ipr]
        if k % 4000 == 0:
            imax = np.unravel_index(np.abs(u1).argmax(), u1.shape)[0]
            eq = u1[:, NTH // 2]
            prof = [np.abs(u1[int((rr - r[0]) / H)]).max()
                    for rr in (5.0, 10.0, 20.0, 40.0)]
            print("  [diag] k=%d max=%.2e at_r=%.2f | r5=%.2e r10=%.2e r20=%.2e r40=%.2e"
                  % (k, np.abs(u1).max(), r[imax], *prof))
    t = (np.arange(nsteps) + 1) * DT
    return t, rec * R_PROBE, Aq, W, r


def run_1d(ell, a_src=A_SRC):
    """一维 Phi 变量对照（同 Neumann 内边界）。"""
    r = (np.arange(NR) + 0.5) * H
    n = r.size
    h2 = H * H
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
        lap[0] = 2 * (v1[1] - v1[0]) / h2
        lap[-1] = 2 * (v1[-2] - v1[-1]) / h2
        pr = np.zeros(n)
        pr[1:-1] = (v1[2:] - v1[:-2]) / (2 * H)
        geo = ell * (ell + 1.0) * inv_r2 if False else ell * (ell + 1.0) / r ** 2
        src = 8 * np.pi * Aq * np.sin(W0 * tk) * W
        v2 = 2 * v1 - v0 + DT ** 2 * (lap + (2.0 / r) * pr - geo * v1 + src)
        v0, v1 = v1, v2
        rec[k] = v1[ipr]
    t = (np.arange(nsteps) + 1) * DT
    return t, rec * R_PROBE


def amp_profile(t, U):
    """带符号振幅：先剥传播相位 w*r，再取实部。"""
    msk = (t >= T_WIN[0]) & (t <= T_WIN[1])
    tt = t[msk]
    UU = U[msk]
    M = np.column_stack([np.cos(W0 * tt), np.sin(W0 * tt), np.ones_like(tt)])
    coef, *_ = np.linalg.lstsq(M, UU, rcond=None)
    z = coef[0] + 1j * coef[1]
    return np.real(z * np.exp(-1j * W0 * R_PROBE))


def proj(v, basis, w):
    return np.sum(v * basis * w) / np.sum(basis ** 2 * w)


def chk(x):
    return np.isfinite(x)


def main():
    print("第 1072 号：Phi 变量三模分离（内边界与阶无关）")
    g = make_grid(NTH)
    th, dth = g[0], g[1]
    w = dth * np.sin(th)
    print("NTH=%d, a_src=%.1f, w_s=%.2f" % (NTH, A_SRC, W0))

    t0, r0, Aq0, W0_, r0_ = run_phi(g, 0, r_start=0.0)
    A0 = amp_profile(t0, r0)
    t4, r4, Aq4, W4, r4_ = run_phi(g, 4, r_start=0.5)
    A4 = amp_profile(t4, r4)
    if not (chk(A0).all() and chk(A4).all()):
        print("  非有限值，终止")
        return

    Yb = [np.sqrt((2 * L + 1) / (4 * np.pi)) * lpmv(0, L, np.cos(th))
          for L in [0, 2, 4]]
    aL = [proj(A0, Yb[i], w) for i in range(3)]
    jl = [spherical_jn(L, W0 * A_SRC) for L in [0, 2, 4]]
    print("  A0 剖面: 极点=%+.4e  1/4=%+.4e  赤道=%+.4e"
          % (A0[0], A0[NTH // 4], A0[NTH // 2]))
    print("  一维对照（Phi 变量，纯 L）: l0=%+.4e  l2=%+.4e  l4=%+.4e"
          % tuple(amp_profile(*run_1d(L)) for L in [0, 2, 4]))

    print("\n[F1] m=0 档三阶分解：a_L 对 c_L0 * j_L")
    print("  幅度: L0=%+.6e  L2=%+.6e  L4=%+.6e" % tuple(aL))
    c = [C00, C20, C40]
    pred = [c[i] * jl[i] for i in range(3)]
    d20 = abs(aL[1] / aL[0] / (pred[1] / pred[0]) - 1.0)
    d40 = abs(aL[2] / aL[0] / (pred[2] / pred[0]) - 1.0)
    print("  a2/a0 = %+.6f，解析 %+.6f，偏差 %.4f（限 0.10）"
          % (aL[1] / aL[0], pred[1] / pred[0], d20))
    print("  a4/a0 = %+.6e，解析 %+.6e，偏差 %.4f（限 0.25）"
          % (aL[2] / aL[0], pred[2] / pred[0], d40))
    if d20 > 0.10 or d40 > 0.25:
        FAIL.append("F1")
        print("  F1 FAIL")
    else:
        print("  F1 PASS")

    print("\n[F2] m=4 档应为纯 L=4（L0、L2 相对份额 <5%）")
    b0 = proj(A4, Yb[0], w)
    b2 = proj(A4, Yb[2], w)
    b4 = proj(A4, np.sin(th) ** 4, w)
    rel = max(abs(b0), abs(b2)) / abs(b4)
    print("  L0=%+.3e  L2=%+.3e  sin4=%+.6e  相对 %.3e" % (b0, b2, b4, rel))
    if rel > 0.05:
        FAIL.append("F2")
        print("  F2 FAIL：不是单阶")
    else:
        print("  F2 PASS")

    print("\n[F3] 远场份额：|a4|^2 / sum|aL|^2 对解析（限 20%）")
    E_obs = b4 ** 2 / np.sum(np.array(aL) ** 2)
    E_pred = 0.25 * jl[2] ** 2 / np.sum((np.array(c) * np.array(jl)) ** 2)
    d3 = abs(E_obs / E_pred - 1.0)
    print("  实测 %.6e，解析 %.6e，偏差 %.4f" % (E_obs, E_pred, d3))
    if not chk(E_obs) or d3 > 0.20:
        FAIL.append("F3")
        print("  F3 FAIL：份额不符")
    else:
        print("  F3 PASS：份额测回")

    print("\n[F4] 恒真检验：把 j_L 全当 1（忽略径向权重）")
    d4 = abs(aL[1] / aL[0] / (c[1] / c[0]) - 1.0)
    print("  a2/a0 = %+.6f，去权重预期 %+.6f，偏差 %.4f（要求 > 0.30）"
          % (aL[1] / aL[0], c[1] / c[0], d4))
    if d4 <= 0.30:
        FAIL.append("F4")
        print("  F4 FAIL：替身不偏离，F1 对径向权重不敏感")
    else:
        print("  F4 PASS")

    print("\n判据 %d/4" % (4 - len(FAIL)) + ("，FAIL: %s" % FAIL if FAIL else ""))


if __name__ == "__main__":
    main()
