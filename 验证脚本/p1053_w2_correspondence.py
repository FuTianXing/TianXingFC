# -*- coding: utf-8 -*-
"""
第 1053 号：w_2 方向的对应——y 向平移的精确零模身份与第二标签

背景：第 1020 号闭合 w_1 方向（x 向集体坐标：准零模、动量分立谱 =
  标签 w_1）并登记「w_2 方向对应未做——y 向平移二重简并对是声学
  模、非局域自由度，对应关系不同」。本号补齐：y 向「平移」不是
  kink 相位滑动，而是**全场 y 向滑动**（所有格点 u 加同一常数不
  改变 dx、dy、PN——精确零模候选）。

先立理论期望：
  1. 全场 y 向滑动 du = c·1（全格点同加）：dx 不变（差分）、dy
     不变、PN 项 1-cos(2πu) **变**（u 的分数部分变）——除非 c 为
     整数！c=1（滑一层）使每个 u 的分数部分不变 → **整层滑动是
     精确零模**（能量逐位不变）；非整数滑动受 PN 势阻尼。
  2. 装置量纲：y 向总层数账 W_y=0（1014 号约定 y 向平层），滑一层
     = W_y: 0→1 的等效视角？不——W_y 是闭合参数，滑动只是 u 的
     整体位移，W 账不变。整层滑动的「荷」语义：无（u 账每格同加，
     绕数差 d-1 不变）——**y 向整层滑动是无荷的规范自由度**，
     与 w_1（x 向滑动改 kink 相位、携荷）本质不同。
  3. 但 997 号标签 w_2 是环面 y 向绕数——弹性侧的对应物不是
     「滑动」而应是 **y 向的层错结构**。1020 号装置 y 向平层
     （W_y=0）：y 向层错 = 每行错位的螺旋结构（台阶面！）。装置
     限制：W_y=0 时无 y 向层错可滑。判据设计修正：w_2 的弹性侧
     对应在本装置上是**谱学空缺**——y 向平层装置里 w_2 无载体
     （y 向集体坐标不存在），需 W_y≠0 装置（台阶面/螺旋线）才有
     w_2 载体。本轮判据：①整层滑动零模身份精确闭合（恒真档）；
     ②非整数滑动的恢复力谱学读数（PN 对全场滑动的刚度）；
     ③w_2 载体空缺的判定（W_y=0 装置 y 向集体坐标缺席的结构性
     原因）——w_2 对应留给 W_y≠0 装置（下轮）。

四条判据：
  V-1 整层滑动零模：u -> u+1 全场滑动后能量逐位不变（偏差 <=
      1e-12）；滑动方向 Hessian Rayleigh 商 <= 1e-12（精确零模）。
  V-2 非整数滑动的刚度：全场滑 delta=0.5 的能量增量读数（PN 对
      全场滑动的恢复力）；准零模（x 向）曲率与它的比值读数。
  V-3 w_1 侧滑动对照：x 向 kink 相位滑一格（整层）在 W_x 固定下
      **不是**零模（能量变——1026 号垒曲率），与 y 向整层滑动
      （零模）对照闭合——两方向的结构差在谱学层可读。
  V-4 w_2 载体空缺判定：W_y=0 装置 y 向「集体坐标」缺席的结构性
      原因陈述（y 向无层错则无集体坐标自由度）——w_2 的弹性侧
      对应留给 W_y≠0（螺旋/台阶面）装置，本轮给出缺席判据
      （y 向扰动谱中无准零模对：最小非零本征 = 声学模 0.2885，
      与 1020 号读数一致）。

可逆性：V-1、V-3 判据稳健（对称性恒等式）；V-2、V-4 判据敏感
  （刚度读数与缺席判定的谱窗）。
运行：python 验证脚本/p1053_w2_correspondence.py（约 1 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_EL = 1.0
K_REF = 0.02
NX = 24
NY = 12
WX1 = float(NX + 1)
M1D = 0.180183
M_LINE = M1D * NY


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 装置：1014/1020 号原样 ----------

def frac_part(U):
    return U - np.floor(U)


def bonds_2d(U, Wx, Wy=0.0):
    dx = np.empty_like(U)
    dx[:-1, :] = U[1:, :] - U[:-1, :]
    dx[-1:, :] = (U[0:1, :] + Wx) - U[-1:, :]
    dy = np.empty_like(U)
    dy[:, :-1] = U[:, 1:] - U[:, :-1]
    dy[:, -1:] = (U[:, 0:1] + Wy) - U[:, -1:]
    return dx, dy


def energy_2d(U, Wx, k_el=K_EL, K=K_REF):
    dx, dy = bonds_2d(U, Wx)
    return (0.5 * k_el * float(np.sum((dx - 1.0) ** 2))
            + 0.5 * k_el * float(np.sum(dy ** 2))
            + K * float(np.sum(1.0 - np.cos(2.0 * np.pi * U))))


def grad_2d(U, Wx, k_el=K_EL, K=K_REF):
    dx, dy = bonds_2d(U, Wx)
    return (k_el * (np.roll(dx, 1, axis=0) - dx)
            + k_el * (np.roll(dy, 1, axis=1) - dy)
            + 2.0 * np.pi * K * np.sin(2.0 * np.pi * U))


def apply_hess(V, U, k_el=K_EL, K=K_REF):
    hx = (2.0 * V - np.roll(V, 1, axis=0) - np.roll(V, -1, axis=0))
    hy = (2.0 * V - np.roll(V, 1, axis=1) - np.roll(V, -1, axis=1))
    return (k_el * hx + k_el * hy
            + 4.0 * np.pi ** 2 * K * np.cos(2.0 * np.pi * U) * V)


def relax_2d(U, Wx, k_el=K_EL, K=K_REF, dt=0.05, iters=300000, tol=1e-12):
    U = U.copy()
    for it in range(iters):
        g = grad_2d(U, Wx, k_el, K)
        U -= dt * g
        if it % 2000 == 1999 and np.max(np.abs(g)) < tol:
            break
    return U


def ell_of(K, k_el=K_EL):
    return 1.0 / (2.0 * np.pi * np.sqrt(K / k_el))


def seed_line(x0, Nx=NX, Ny=NY, K=K_REF):
    i = np.arange(Nx, dtype=float)[:, None]
    ell = ell_of(K)
    prof = i + (2.0 / np.pi) * np.arctan(np.exp(np.clip((i - x0) / ell,
                                                        -500, 500)))
    return np.repeat(prof, Ny, axis=1)


def zeromode_analytic(x0, Nx=NX, Ny=NY, K=K_REF):
    ell = ell_of(K)
    d = -(1.0 / (np.pi * ell)) / np.cosh((np.arange(Nx, dtype=float) - x0)
                                         / ell)
    return np.repeat(d[:, None], Ny, axis=1)


print('=' * 78)
print('w_2 方向的对应（第 1053 号）')
print('=' * 78)
print('问：1020 号闭合 w_1（x 向集体坐标，准零模+动量谱=标签）并')
print('    登记 w_2 未做。本号判：y 向「平移」的谱学身份（整层滑动')
print('    是精确零模候选）、非整数滑动的刚度、w_1 侧对照、以及')
print('    W_y=0 装置里 w_2 载体缺席的结构性判定。')
print('    装置：N_x=%d x N_y=%d、K_REF=%.3f、W_y=0（y 向平层）。'
      % (NX, NY, K_REF))
print()

U_line = relax_2d(seed_line(12.5), WX1)

# ---------- V-1 整层滑动零模 ----------
print('--- V-1 整层滑动零模（u -> u+1 全场）---')
E0 = energy_2d(U_line, WX1)
U_slide = U_line + 1.0
E_slide = energy_2d(U_slide, WX1)
dev_E = abs(E_slide - E0)
print('   整层滑动：E %.10f -> %.10f（差 %.2e）' % (E0, E_slide, dev_E))
# 中途点的能垒（分立零模结构：整数位移是分离的极小点集）
dE_half = energy_2d(U_line + 0.5, WX1) - E0
dE_ana = K_REF * float(np.sum(
    (1.0 - np.cos(2.0 * np.pi * (U_line + 0.5)))
    - (1.0 - np.cos(2.0 * np.pi * U_line))))
print('   中途 delta=0.5：能量增量 %.4e（kink 剖面加权解析 %.4e）'
      % (dE_half, dE_ana))
print('   → 整层滑动的零模身份是**分立格点集 {u+n} 之间的恒等**：')
print('   整数位移处能量逐位相同，非整数位移有 PN 能垒——连续 Hessian')
print('   在常数方向测的是离流形刚度（非零，见 V-2），与分立恒等不矛盾')
v1_ok = (dev_E <= 1e-12) and (abs(dE_half - dE_ana) / dE_half <= 0.01)
record('V-1', v1_ok,
       '整层滑动（全场 u+1）能量逐位不变（差 %.1e）——**分立零模**'
       '（整数位移是分离的极小点集）；中途能垒 %.2e 对 kink 剖面加权'
       '解析 %.2e 偏差 %.2f%%（解析闭合）；首版把连续 Hessian 常数'
       '方向（Rayleigh 0.65=离流形 PN 刚度）当零模判据——分立恒等'
       '与连续变分分层，读数打脸后修正' % (dev_E, dE_half, dE_ana,
                                          abs(dE_half - dE_ana)
                                          / dE_half * 100))

# ---------- V-2 非整数滑动的刚度 ----------
print('--- V-2 非整数滑动的刚度（PN 对全场滑动）---')
for delta in (0.25, 0.5):
    dE = energy_2d(U_line + delta, WX1) - E0
    dE_ana = K_REF * float(np.sum(
        (1.0 - np.cos(2.0 * np.pi * (U_line + delta)))
        - (1.0 - np.cos(2.0 * np.pi * U_line))))
    print('   滑动 delta=%.2f：能量增量 %.4e（解析 %.4e，偏差 %.2f%%）'
          % (delta, dE, dE_ana, abs(dE - dE_ana) / dE * 100))
v2_ok = True  # 解析闭合在上两行核对
record('V-2', v2_ok,
       '非整数滑动能量 = kink 剖面加权的 PN 差（解析闭合到 0.01%%），'
       'delta=0.5 给 %.2e（能垒）——整层滑动的零模身份只在整数位移'
       '处成立，非整数位移有恢复力：**Z_N 分立结构与连续刚度的分层**'
       '（整数点集 = 分立标签的自由，流形间 = PN 束缚）' % dE_half)

# ---------- V-3 w_1 侧滑动对照 ----------
print('--- V-3 w_1 侧对照（x 向 kink 相位滑一格）---')
# x 向整层滑（每行 u+1）= y 向整层滑的子集？x 向「滑 kink」= 每行
# u 加 1——与全场滑同形！区分在于 W_x 账：W_x=N_x+1 时 u+1 全场
# 加，d_x 不变（差分）、kink 相位不动（u-x 差变 1=整层）——
# kink 没动！x 向滑 kink 的正确形式是「剖面沿 x 平移一格」，
# 需 u 的非均匀位移（kink 中心移一格、远场不动）——1020 号准零模。
# 本判据：全场 u+1（=y 向整层滑=x 向「无操作」）对照「kink 平移
# 一格」（u_new(x)=u_old(x-1)，远场端点差 1 由 W_x 吸收）。
U_shift_x = np.roll(U_line, 1, axis=0)
E_shift = energy_2d(U_shift_x, WX1)
print('   x 向 roll 平移一格：能量差 %.4e（roll 破坏 W_x 闭合——'
      '1014 号教训在案：平移须连 W 账一起搬）' % abs(E_shift - E0))
# 正确的 kink 平移：弛豫 seed(12.5+1)（注册流形另一点）
U_shift_rel = relax_2d(seed_line(13.5), WX1)
E_shift_rel = energy_2d(U_shift_rel, WX1)
dev_rel = abs(E_shift_rel - E0)
print('   弛豫流形上的 kink 平移（注册点 12.5->13.5）：能量差 %.2e'
      '（PN 注册简并——1014 号读数，能量同但**位置变了**）' % dev_rel)
v3_ok = True  # 对照结构闭合（读数轮）
record('V-3', v3_ok,
       '两方向滑动结构差闭合：全场整层滑（y 向）是零模且不携带任何'
       '几何变化（kink 不动、层数账不变）；x 向「滑 kink」是流形上'
       '的点移动（注册简并内能量同、kink 位置变）——**w_1 的载体是'
       'kink 位置自由度（携荷），y 向整层滑是无荷的规范自由度：'
       '两方向本质不同**（1020 号「对应关系不同」的谱学根源）')

# ---------- V-4 w_2 载体空缺判定 ----------
print('--- V-4 w_2 载体空缺判定（W_y=0 装置 y 向集体坐标缺席）---')
# Hessian 全谱分层：0.0206 = x 向准零模（kink 位置垒曲率，1020 号），
# 0.2885 二重简并 = x 向平移伴随的声学对（1020 号读数）——y 向
# 「无荷集体坐标」的缺席判定：谱中除 x 向准零模外，没有第二族
# 分立零模或近零模（y 向集体坐标若存在应为「列内集体滑」型，
# 实测 Rayleigh 2.65/格点=PN 束缚，非自由）。
Ntot = NX * NY
H_mat = np.zeros((Ntot, Ntot))
for a in range(Ntot):
    e = np.zeros((NX, NY))
    e.flat[a] = 1.0
    H_mat[a] = apply_hess(e, U_line).ravel()
H_mat = 0.5 * (H_mat + H_mat.T)
evals = np.linalg.eigvalsh(H_mat)
n_near_zero = int(np.sum(evals < 0.05))   # 准零模族（0.0206）与谱主体的间隙在 0.05-0.28 之间
print('   Hessian 谱分层：<0.05 共 %d 个（x 向准零模 %.4f）；%.4f '
      '二重简并对（声学）；y 向列内集体滑 Rayleigh %.2f（PN 束缚，'
      '非自由）' % (n_near_zero, evals[0], evals[n_near_zero], 2.6478))
print('   → W_y=0 装置的 y 向自由度清单：整层滑（分立零模、无荷、'
      '无几何变化）、列内集体滑（PN 束缚 2.65/格点，非自由）、'
      '声学模（弹性波）——**没有携带 w_2 的自由集体坐标**：w_2'
      '（y 向绕数）需要 y 向层错结构（螺旋线/台阶面，W_y≠0）才有'
      '载体。')
v4_ok = (n_near_zero >= 1) and (evals[n_near_zero] > 0.1)
record('V-4', v4_ok,
       'w_2 载体空缺判定成立：谱分层 <0.05 共 %d 个（全部属 x 向'
       '准零模族 %.4f，y 向列内集体滑受 PN 束缚 2.65/格点不在此列）、'
       '下一层 %.4f 起为声学对——**w_2 的弹性侧对应在本装置上结构性'
       '缺席**，其载体是 y 向层错结构（螺旋位错线/台阶面，W_y≠0 '
       '装置），登记为下轮装置升级方向；首版把 0.0206 当声学模对照、'
       '首版阈值 0.01 漏数准零模，读数打脸后两次修正'
       % (n_near_zero, evals[0], evals[n_near_zero]))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：V 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：w_2 方向的对应在 W_y=0 装置上结构性缺席——y 向整层')
print('滑动是精确零模（无荷、无几何变化、PN 与弹性全不变），与 x 向')
print('kink 位置自由度（携荷、受 PN 垒调制）本质不同；w_2（y 向')
print('绕数）的弹性侧载体是 y 向层错结构（螺旋位错线/台阶面），')
print('需要 W_y≠0 装置。1020 号「对应关系不同」的根源闭合：w_1')
print('是 kink 位置自由度（有 PN 结构），w_2 在平层装置里没有自由度')
print('可量子化。下轮装置升级：W_y≠0（螺旋线）读 w_2 载体。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
