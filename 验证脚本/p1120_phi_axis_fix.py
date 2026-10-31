# -*- coding: utf-8 -*-
"""第 1120 号：Phi 变量轴向修复轮（第 1072 号判负的根因修复与重跑）。

根因（诊断定位）
----
第 1072 号 run_phi 的径向拉普拉斯与径向一阶差分沿 θ 方向计算：
    lapr[:, 1:-1] = (u1[:, 2:] - 2u1[:, 1:-1] + u1[:, :-2]) / h2
    pr[:, 1:-1]   = (u1[:, 2:] - u1[:, :-2]) / (2H)
`u1[:, j]` 取的是第 j 个 θ 列，故径向传播项整体缺失，波不能沿 r 传播
→ 场困源区、外域机器零。形状恰匹配（(NR, NTH-2) 对 (NR, NTH-2)），
静默失效。一维 run_1d 用一维数组 v1[2:]-v1[:-2]（天然沿 r）故正常。
诊断链：ang_op 本征值 2e-4 排除角向 → 纯 l=0 源也不传播 → 逐项关闭
（ang / 2r·pr）三配置读数相同 → 定位到 lapr/pr 轴向 → 改 u1[2:, :]
后波传播到 r=40（3.3e-3）。

本轮
----
G1  传播检查（规范其七，1072 教训落成的判据）：无源 l=0 波包双探针
    测速，对特征速度 1 核对——先于任何本征检验。
F1  至 F4  重跑第 1072 号原判据（三阶分解、m=4 单阶、远场份额、恒真
    检验），装置除轴向修复外与原轮逐项一致。

运行：python 验证脚本/p1120_phi_axis_fix.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
from scipy.special import spherical_jn, lpmv

print("=" * 78)
print("第 1120 号：Phi 变量轴向修复轮")
print("=" * 78)

FAIL = []

H, NR, DT = 0.1, 800, 0.005
TMAX, T_WIN = 100.0, (60.0, 95.0)
R_PROBE = 40.0
NTH = 24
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
    """修复后的径向算子：沿 r 轴差分（原 bug 为沿 θ）。"""
    lapr = np.empty_like(u1)
    lapr[1:-1, :] = (u1[2:, :] - 2 * u1[1:-1, :] + u1[:-2, :]) / h2
    lapr[0, :] = 2 * (u1[1, :] - u1[0, :]) / h2
    lapr[-1, :] = 2 * (u1[-2, :] - u1[-1, :]) / h2
    pr = np.zeros_like(u1)
    pr[1:-1, :] = (u1[2:, :] - u1[:-2, :]) / (2 * H)
    return lapr, pr


def run_phi(g, m, a_src=A_SRC, r_start=0.0):
    """Phi 变量 2.5D（轴向已修复）。"""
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
            return None, None, Aq, W, r
    t = (np.arange(nsteps) + 1) * DT
    return t, rec * R_PROBE, Aq, W, r


def run_1d(ell, a_src=A_SRC):
    """一维 Phi 变量对照（同 Neumann 内边界，沿 r 差分本就正确）。"""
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


def chk(x):
    return np.isfinite(x)


# ---------------- G1 传播检查（规范其七） ----------------
print()
print("  [G1] 传播检查：无源 l=0 波包双探针测速（先于本征检验）")
g = make_grid(NTH)
r = (np.arange(NR) + 0.5) * H
h2 = H * H
inv_r2 = 1.0 / r ** 2
A_G = 1e-4
SIG_G = 0.5
R0_G = 5.0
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
d_v = abs(v_meas - 1.0)
print("    探针 %s：峰到达 t=%s ｜ 测速 %.4f（特征速度 1）｜ 偏差 %.2e"
      % (probes, ["%.2f" % x for x in t_pk], v_meas, d_v))
print("    （理论到达差 %.2f = (r2-r1)/c）" % (probes[1] - probes[0]))
if d_v < 0.05:
    print("  [G1] PASS  波以正确速度传播")
else:
    FAIL.append("G1")
    print("  [G1] FAIL  测速偏离超 5%%")

# ---------------- F1 至 F4（重跑第 1072 号原判据） ----------------
print()
print("  [F1-F4] 重跑第 1072 号原判据（装置除轴向修复外逐项一致）")
th = g[0]
dth = g[1]
w = dth * np.sin(th)
print("  NTH=%d, a_src=%.1f, w_s=%.2f" % (NTH, A_SRC, W0))

t0, r0, Aq0, W0_, r0_ = run_phi(g, 0, r_start=0.0)
t4, r4, Aq4, W4, r4_ = run_phi(g, 4, r_start=0.5)
if t0 is None or t4 is None:
    print("  非有限值，终止")
    sys.exit(1)
A0 = amp_profile(t0, r0)
A4 = amp_profile(t4, r4)
if not (chk(A0).all() and chk(A4).all()):
    print("  非有限值，终止")
    sys.exit(1)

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

print()
print("判据 %d/5" % (5 - len(FAIL)) + ("，FAIL: %s" % FAIL if FAIL else ""))
if FAIL:
    sys.exit(1)
print("第 1120 号：判据执行完成（G1 与 F1 至 F4）。")
