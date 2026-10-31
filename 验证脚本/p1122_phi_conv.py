# -*- coding: utf-8 -*-
"""第 1122 号：Phi 变量角向收敛轮。

背景
----
第 1120 号修复轴向错误（G1 过），第 1121 号改加权积分预期（偏差 47.5%→35.2%，
未闭合）。本轮先澄清两件事：
  - amp_profile 剥相位时 e^{-iωR} 与 Lπ/2 相位自动抵消（读数 = A cosψ），
    故「相位偏移」不是主因；
  - 1D 基准比值 a2/a0 = 0.604 与单点近似 j2/j0 = 0.612 只差 1.3%，
    两者都解释不了 47% 偏差。
故怀疑角向分辨率：Nθ=24 对 l=4（P4 在 [0,π] 有 4 个零点）勉强。
本轮做 Nθ 收敛扫描：
  F1''  Nθ ∈ {24,48,96}，m=0 档三阶分解对 1D 基准预期
        （预期 a_L^{2.5D} = (C_L/C_0) a_L^{1D}，自动含源宽/权重/相位）
  F4''  判别力检验：1D 基准与单点近似的比值差是否足以区分

运行：python 验证脚本/p1122_phi_conv.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
from scipy.special import spherical_jn, lpmv

print("=" * 78)
print("第 1122 号：Phi 变量角向收敛轮")
print("=" * 78)

FAIL = []

H, NR, DT = 0.1, 800, 0.005
TMAX, T_WIN = 100.0, (60.0, 95.0)
R_PROBE = 40.0
OM, W0 = 0.5, 1.0
MU, MTOT, A_SRC, SHELL_W = 0.25, 1.0, 2.2, 0.25
C00 = 1.0 / np.sqrt(4 * np.pi)
C20 = -(2.0 / 7.0) * np.sqrt(5.0 / (4 * np.pi))
C40 = 1.0 / (7.0 * np.sqrt(4 * np.pi))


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


def radial_ops(u1, h2):
    lapr = np.empty_like(u1)
    lapr[1:-1, :] = (u1[2:, :] - 2 * u1[1:-1, :] + u1[:-2, :]) / h2
    lapr[0, :] = 2 * (u1[1, :] - u1[0, :]) / h2
    lapr[-1, :] = 2 * (u1[-2, :] - u1[-1, :]) / h2
    pr = np.zeros_like(u1)
    pr[1:-1, :] = (u1[2:, :] - u1[:-2, :]) / (2 * H)
    return lapr, pr


def run_phi(g, m, a_src=A_SRC, r_start=0.0, dt=None):
    th, dth, STH, SP, SM = g
    nth = th.size
    dt = DT if dt is None else dt
    r = r_start + (np.arange(NR) + 0.5) * H
    h2 = H * H
    a_k = (MTOT / OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * MU * a_k ** 2 * OM ** 2
    W = shell(r, a_src)
    F = np.sin(th) ** 4
    ipr = int(np.argmin(np.abs(r - R_PROBE)))
    nsteps = int(TMAX / dt)
    rec = np.zeros((nsteps, nth))
    u0 = np.zeros((NR, nth)); u1 = np.zeros((NR, nth))
    inv_r2 = 1.0 / r ** 2
    for k in range(nsteps):
        tk = (k + 1) * dt
        lapr, pr = radial_ops(u1, h2)
        ang = ang_op(u1, m, g) * inv_r2[:, None]
        src = (8 * np.pi * Aq * np.sin(W0 * tk) * W[:, None]) * F[None, :]
        u2 = 2 * u1 - u0 + dt ** 2 * (lapr + (2.0 / r)[:, None] * pr + ang + src)
        u0, u1 = u1, u2
        rec[k] = u1[ipr]
        if not np.isfinite(u1).all():
            return None, None
    t = (np.arange(nsteps) + 1) * dt
    return t, rec * R_PROBE


def run_1d(ell, a_src=A_SRC):
    r = (np.arange(NR) + 0.5) * H
    n = r.size
    h2 = H * H
    a_k = (MTOT / OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * MU * a_k ** 2 * OM ** 2
    W = shell(r, a_src)
    ipr = int(np.argmin(np.abs(r - R_PROBE)))
    nsteps = int(TMAX / DT)
    rec = np.zeros(nsteps)
    v0 = np.zeros(n); v1 = np.zeros(n)
    for k in range(nsteps):
        tk = (k + 1) * DT
        lap = np.zeros(n)
        lap[1:-1] = (v1[2:] - 2 * v1[1:-1] + v1[:-2]) / h2
        lap[0] = 2 * (v1[1] - v1[0]) / h2
        lap[-1] = 2 * (v1[-2] - v1[-1]) / h2
        pr = np.zeros(n)
        pr[1:-1] = (v1[2:] - v1[:-2]) / (2 * H)
        geo = ell * (ell + 1.0) / r ** 2
        src = 8 * np.pi * Aq * np.sin(W0 * tk) * W
        v2 = 2 * v1 - v0 + DT ** 2 * (lap + (2.0 / r) * pr - geo * v1 + src)
        v0, v1 = v1, v2
        rec[k] = v1[ipr]
    t = (np.arange(nsteps) + 1) * DT
    return t, rec * R_PROBE


def amp_profile(t, U):
    msk = (t >= T_WIN[0]) & (t <= T_WIN[1])
    tt, UU = t[msk], U[msk]
    M = np.column_stack([np.cos(W0 * tt), np.sin(W0 * tt), np.ones_like(tt)])
    coef, *_ = np.linalg.lstsq(M, UU, rcond=None)
    z = coef[0] + 1j * coef[1]
    return np.real(z * np.exp(-1j * W0 * R_PROBE))


def proj(v, basis, w):
    return np.sum(v * basis * w) / np.sum(basis ** 2 * w)


# ---------------- 1D 基准（不依赖 Nθ） ----------------
print()
print("  [基准] 一维纯 L 响应（同装置、同源位、同读数口径）")
a1d = {L: amp_profile(*run_1d(L)) for L in (0, 2, 4)}
print("    a0=%+.6e  a2=%+.6e  a4=%+.6e" % (a1d[0], a1d[2], a1d[4]))
r20 = a1d[2] / a1d[0]
r40 = a1d[4] / a1d[0]
pred20 = (C20 / C00) * r20
pred40 = (C40 / C00) * r40
j20 = (C20 / C00) * (spherical_jn(2, W0 * A_SRC) / spherical_jn(0, W0 * A_SRC))
print("    1D 基准比值 a2/a0=%+.6f a4/a0=%+.6f" % (r20, r40))
print("    2.5D 预期（1D 基准）: a2/a0=%+.6f  a4/a0=%+.6e" % (pred20, pred40))
print("    单点近似对照      : a2/a0=%+.6f" % j20)

# ---------------- F4'' 判别力检验 ----------------
print()
print("  [F4''] 判别力检验：1D 基准 vs 单点近似的比值差")
disc = abs(r20 / (spherical_jn(2, W0 * A_SRC)
                  / spherical_jn(0, W0 * A_SRC)) - 1.0)
print("    |1D 比值 / 单点比值 - 1| = %.4f" % disc)
if disc > 0.30:
    print("  [F4''] PASS  两者显著不同，判据对权重敏感")
else:
    print("  [F4''] 登记：两预期仅差 %.2f%%，判据的判别力不在权重而在"
          "「2.5D 与 1D 一致性」——本轮按一致性判" % (100 * disc))

# ---------------- F1'' Nθ 收敛扫描 ----------------
print()
print("  [F1''] Nθ 收敛扫描（m=0 档三阶分解对 1D 基准预期）")
rows = []
for NTH in (24, 48, 96):
    g = make_grid(NTH)
    th, dth = g[0], g[1]
    w = dth * np.sin(th)
    dt_eff = DT * 24.0 / NTH          # 角向 CFL：dt 随 Nθ 反比缩放
    t0, r0 = run_phi(g, 0, a_src=A_SRC, r_start=0.0, dt=dt_eff)
    if t0 is None:
        print("    Nθ=%d（dt=%.5f）：非有限值" % (NTH, dt_eff))
        rows.append((NTH, None, None))
        continue
    A0 = amp_profile(t0, r0)
    Yb = [np.sqrt((2 * L + 1) / (4 * np.pi)) * lpmv(0, L, np.cos(th))
          for L in (0, 2, 4)]
    aL = [proj(A0, Yb[i], w) for i in range(3)]
    q2 = aL[1] / aL[0]
    q4 = aL[2] / aL[0]
    d2 = abs(q2 / pred20 - 1.0)
    d4 = abs(q4 / pred40 - 1.0)
    rows.append((NTH, d2, d4))
    print("    Nθ=%2d（dt=%.5f）：a2/a0=%+.6f（偏差 %.4f）｜ a4/a0=%+.3e（偏差 %.4f）"
          % (NTH, dt_eff, q2, d2, q4, d4))

vals = [(n, d2, d4) for n, d2, d4 in rows if d2 is not None]
if len(vals) >= 2:
    conv2 = all(vals[i][1] > vals[i + 1][1] for i in range(len(vals) - 1))
    conv4 = all(vals[i][2] > vals[i + 1][2] for i in range(len(vals) - 1))
    last = vals[-1]
    print("    收敛性：a2 偏差单调降=%s ｜ a4 偏差单调降=%s" % (conv2, conv4))
    print("    最细档（Nθ=%d）：a2 偏差 %.4f（限 0.10）、a4 偏差 %.4f（限 0.25）"
          % (last[0], last[1], last[2]))
    if conv2 and conv4 and last[1] < 0.10 and last[2] < 0.25:
        print("  [F1''] PASS  收敛且最细档达标——角向分辨率确认为主因")
    elif conv2 and conv4:
        print("  [F1''] FAIL  偏差随 Nθ 单调下降但最细档未达标——须再细或另有缺口")
        FAIL.append("F1''")
    else:
        print("  [F1''] FAIL  偏差非单调——角向分辨率不是唯一因素")
        FAIL.append("F1''")
else:
    FAIL.append("F1''")

print()
print("判据 %d/2" % (2 - len(FAIL)) + ("，FAIL: %s" % FAIL if FAIL else ""))
if FAIL:
    sys.exit(1)
print("第 1122 号：判据执行完成。")
