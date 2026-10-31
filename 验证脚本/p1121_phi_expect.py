# -*- coding: utf-8 -*-
"""第 1121 号：Phi 变量预期重写轮。

背景
----
第 1120 号定位并修复 1072 的轴向错误后，G1 测速 0.9955 过而 F1 至 F4
未过（1/5），归因为原判据解析预期单点近似：
  - 源宽 ωσ=0.25，远场振幅应为 ∫ j_L(ωr) W(r) r²dr（加权积分）
  - L=2 离心截止 r_c=√6/ω=2.449，源中心 2.2 在其内、源宽跨越该半径
  - m=4 档 L=4 截止 r_c=√20/ω=4.47，源（1.95 至 2.45）整体在渐逝区
本轮：
  F1'  m=0 档预期改加权积分（源仍 2.2）
  F2'  m=4 档源移到 a=6.0（>4.47 传播区）重做单阶性
  F3'  同档远场份额（解析同用加权积分）
  F4'  恒真检验
  G1   传播检查（复用，装置层前置）

运行：python 验证脚本/p1121_phi_expect.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
from scipy.special import spherical_jn, lpmv

print("=" * 78)
print("第 1121 号：Phi 变量预期重写轮")
print("=" * 78)

FAIL = []

H, NR, DT = 0.1, 800, 0.005
TMAX, T_WIN = 100.0, (60.0, 95.0)
R_PROBE = 40.0
NTH = 24
OM, W0 = 0.5, 1.0
MU, MTOT, A_SRC, SHELL_W = 0.25, 1.0, 2.2, 0.25
A_SRC_M4 = 6.0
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


def run_phi(g, m, a_src=A_SRC, r_start=0.0):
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
    u0 = np.zeros((NR, nth)); u1 = np.zeros((NR, nth))
    inv_r2 = 1.0 / r ** 2
    for k in range(nsteps):
        tk = (k + 1) * DT
        lapr, pr = radial_ops(u1, h2)
        ang = ang_op(u1, m, g) * inv_r2[:, None]
        src = (8 * np.pi * Aq * np.sin(W0 * tk) * W[:, None]) * F[None, :]
        u2 = 2 * u1 - u0 + DT ** 2 * (lapr + (2.0 / r)[:, None] * pr + ang + src)
        u0, u1 = u1, u2
        rec[k] = u1[ipr]
        if not np.isfinite(u1).all():
            print("  非有限值 @k=%d" % k)
            return None, None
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


def jbar(ell, a_src):
    """源宽加权平均 ∫ j_L(ωr) W(r) r²dr / ∫ W(r) r²dr。"""
    r = (np.arange(NR) + 0.5) * H
    W = shell(r, a_src)
    jl = spherical_jn(ell, W0 * r)
    return np.sum(jl * W * r ** 2) / np.sum(W * r ** 2)


g = make_grid(NTH)
th, dth = g[0], g[1]
w = dth * np.sin(th)

# ---------------- G1 传播检查 ----------------
print()
print("  [G1] 传播检查：无源 l=0 波包双探针测速")
r = (np.arange(NR) + 0.5) * H
h2 = H * H
inv_r2 = 1.0 / r ** 2
A_G, SIG_G, R0_G = 1e-4, 0.5, 5.0
u0 = (A_G * np.exp(-(r - R0_G) ** 2 / (2 * SIG_G ** 2)))[:, None] \
    * np.ones((1, NTH))
u1 = u0.copy()
probes = [15.0, 25.0]
ip = [int(np.argmin(np.abs(r - pp))) for pp in probes]
hist = {p: [] for p in probes}
nst_g = int(60.0 / DT)
for k in range(nst_g):
    lapr, pr = radial_ops(u1, h2)
    ang = ang_op(u1, 0, g) * inv_r2[:, None]
    u2 = 2 * u1 - u0 + DT ** 2 * (lapr + (2.0 / r)[:, None] * pr + ang)
    u0, u1 = u1, u2
    for pp, ii in zip(probes, ip):
        hist[pp].append(np.abs(u1[ii]).max())
t_g = (np.arange(nst_g) + 1) * DT
t_pk = [t_g[int(np.argmax(hist[pp]))] for pp in probes]
v_meas = (probes[1] - probes[0]) / (t_pk[1] - t_pk[0])
print("    探针 %s：峰到达 t=%s ｜ 测速 %.4f（特征 1）｜ 偏差 %.2e"
      % (probes, ["%.2f" % x for x in t_pk], v_meas, abs(v_meas - 1.0)))
if abs(v_meas - 1.0) < 0.05:
    print("  [G1] PASS")
else:
    FAIL.append("G1")
    print("  [G1] FAIL")

# ---------------- F1' m=0 档加权积分预期 ----------------
print()
print("  [F1'] m=0 档三阶分解：预期改源宽加权积分（源 a=2.2）")
t0, r0 = run_phi(g, 0, a_src=A_SRC, r_start=0.0)
if t0 is None:
    print("  非有限值，终止"); sys.exit(1)
A0 = amp_profile(t0, r0)
Yb = [np.sqrt((2 * L + 1) / (4 * np.pi)) * lpmv(0, L, np.cos(th))
      for L in [0, 2, 4]]
aL = [proj(A0, Yb[i], w) for i in range(3)]
c = [C00, C20, C40]
jb = [jbar(L, A_SRC) for L in [0, 2, 4]]
j1p = [spherical_jn(L, W0 * A_SRC) for L in [0, 2, 4]]
print("    加权平均 j̄: L0=%+.6f L2=%+.6f L4=%+.6f" % tuple(jb))
print("    单点 j(ωa)  : L0=%+.6f L2=%+.6f L4=%+.6f" % tuple(j1p))
print("    幅度: L0=%+.6e  L2=%+.6e  L4=%+.6e" % tuple(aL))
for tag, jv in (("加权", jb), ("单点", j1p)):
    p2 = (c[1] * jv[1]) / (c[0] * jv[0])
    p4 = (c[2] * jv[2]) / (c[0] * jv[0])
    d2 = abs(aL[1] / aL[0] / p2 - 1.0)
    d4 = abs(aL[2] / aL[0] / p4 - 1.0)
    print("    %s预期: a2/a0 解析 %+.6f 偏差 %.4f ｜ a4/a0 解析 %+.6e 偏差 %.4f"
          % (tag, p2, d2, p4, d4))
p2w = (c[1] * jb[1]) / (c[0] * jb[0])
p4w = (c[2] * jb[2]) / (c[0] * jb[0])
d20 = abs(aL[1] / aL[0] / p2w - 1.0)
d40 = abs(aL[2] / aL[0] / p4w - 1.0)
if d20 > 0.10 or d40 > 0.25:
    FAIL.append("F1'")
    print("  F1' FAIL")
else:
    print("  F1' PASS")

# ---------------- F2'/F3' m=4 档源移 a=6.0 ----------------
print()
print("  [F2'/F3'] m=4 档源移 a=6.0（>r_c=4.47 传播区）")
t4, r4 = run_phi(g, 4, a_src=A_SRC_M4, r_start=0.5)
if t4 is None:
    print("  非有限值，终止"); sys.exit(1)
A4 = amp_profile(t4, r4)
b0 = proj(A4, Yb[0], w)
b2 = proj(A4, Yb[2], w)
b4 = proj(A4, np.sin(th) ** 4, w)
rel = max(abs(b0), abs(b2)) / abs(b4)
print("    L0=%+.3e  L2=%+.3e  sin4=%+.6e  相对 %.3e（限 0.05）"
      % (b0, b2, b4, rel))
if rel > 0.05:
    FAIL.append("F2'")
    print("  F2' FAIL：不是单阶")
else:
    print("  F2' PASS")

jb4 = [jbar(L, A_SRC_M4) for L in [0, 2, 4]]
E_obs = b4 ** 2 / np.sum(np.array(aL) ** 2)
E_pred = 0.25 * jb4[2] ** 2 / np.sum((np.array(c) * np.array(jb4)) ** 2)
d3 = abs(E_obs / E_pred - 1.0) if E_pred > 0 else float("inf")
print("    远场份额：实测 %.6e，解析（加权）%.6e，偏差 %.4f（限 0.20）"
      % (E_obs, E_pred, d3))
if not np.isfinite(d3) or d3 > 0.20:
    FAIL.append("F3'")
    print("  F3' FAIL：份额不符")
else:
    print("  F3' PASS：份额测回")

# ---------------- F4' 恒真检验 ----------------
print()
print("  [F4'] 恒真检验：j_L 全当 1（忽略径向权重）")
d4 = abs(aL[1] / aL[0] / (c[1] / c[0]) - 1.0)
print("    a2/a0 = %+.6f，去权重预期 %+.6f，偏差 %.4f（要求 > 0.30）"
      % (aL[1] / aL[0], c[1] / c[0], d4))
if d4 <= 0.30:
    FAIL.append("F4'")
    print("  F4' FAIL：替身不偏离")
else:
    print("  F4' PASS")

print()
print("判据 %d/5" % (5 - len(FAIL)) + ("，FAIL: %s" % FAIL if FAIL else ""))
if FAIL:
    sys.exit(1)
print("第 1121 号：判据执行完成（G1 与 F1' 至 F4'）。")
