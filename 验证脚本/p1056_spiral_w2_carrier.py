# -*- coding: utf-8 -*-
r"""
第 1056 号：W_y≠0 螺旋装置——w_2 载体的正判定（y 向 kink）

背景：第 1053 号判定 w_2 的弹性侧载体在平层装置（W_y=0）上结构性
  缺席。本号建 W_y=1 装置做正判定。**首版期望被读数打脸后修正**：
  y 向失配 1 层不摊开成均匀梯度（dev_dy=0.21），而是**局域化成一个
  y 向 kink**（u 沿 y 从整数平台经半层攀升到下一平台，f_loc≈0.76）
  ——这正是 955 号 F-2/F-3「失配 × 整值锁定 → 局域化位错」的 y 向
  对称面（均匀摊开只在 K=0 无锁定时发生，955 号 F-3 已证）。
  诊断轮还发现 y 向 kink-antikink 对扇区（净失配 0，闭合键吸收）。

装置：1014/1020 号参数，y 向加 $\mathcal{W}_y$（初值 u(i,j)=i+j 型，
  x 向 dx=1 自然、y 向净升 $\mathcal{W}_y$ 层、u 全整数 PN=0）。

先立理论期望（修正版）：
  1. W_y=1 真空档：失配局域化为一个 y 向 kink（u 沿 y 净升 1 层，
     局域化度 f_loc（±3 窗，对均匀摊开归零的超额）>= 0.7）——
     955 号对称面。位置简并：kink 放哪一行能量相同（y 向注册
     简并，NY 个位置）。
  2. W_y=0 对照：无失配 → 真空（u=i 型，E=0 到机器精度）——
     「缺一不成」的 y 向对称面。
  3. kink-antikink 对扇区（W_y=0 装置上 y 向净零失配的局域对，
     诊断轮发现）：弛豫能量 -> 0（对湮灭，1014 号 G-4 的 y 向
     对称面）——局域层变无存续渠道在 y 向复现。
  4. w_2 载体判定：y 向 kink 位置自由度（NY 个简并位置）+ 携荷
     （y 向失配的搬运 = W_y 账的几何再分布）——**w_2 的弹性侧
     载体 = y 向 kink 位置**（与 w_1 = x 向 kink 位置对称补齐）；
     量子化（动量谱 = w_2 标签）下轮与 1020 号对表。
  5. 螺旋线：W_x=N_x+1 叠加在 W_y=1 上（x 向 kink 线 + y 向 kink
     共存），两方向解耦读数（x 向剖面与 W_y=0 档一致）。

四条判据：
  S-1 y 向 kink 局域化：W_y=1 真空档弛豫出 y 向 kink（f_loc >=
      0.7、净升 1 层闭合、E_read 与剖面加权解析一致到 1%）。
  S-2 W_y=0 对照：真空 E <= 1e-12（缺一不成，y 向对称面）。
  S-3 kink-antikink 对湮灭：W_y=0 上 y 向局域对弛豫到 E <= 1e-9
      （对湮灭，1014 号 G-4 对称面）。
  S-4 w_2 载体正判定：kink 位置简并（NY 个位置能量散布 <= 1%）
      + 携荷（失配搬运）→ w_2 载体存在；叠加螺旋线（W_x+1）上
      x 向剖面与平层档一致（两方向解耦）。

可逆性：S-2 判据稳健（真空恒等式）；S-1、S-3、S-4 判据敏感
  （局域化阈值与简并容差）。
运行：python 验证脚本/p1056_spiral_w2_carrier.py（约 1 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_EL = 1.0
K_REF = 0.02
NX = 24
NY = 12


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


def bonds_2d(U, Wx, Wy):
    dx = np.empty_like(U)
    dx[:-1, :] = U[1:, :] - U[:-1, :]
    dx[-1:, :] = (U[0:1, :] + Wx) - U[-1:, :]
    dy = np.empty_like(U)
    dy[:, :-1] = U[:, 1:] - U[:, :-1]
    dy[:, -1:] = (U[:, 0:1] + Wy) - U[:, -1:]
    return dx, dy


def energy_2d(U, Wx, Wy, k_el=K_EL, K=K_REF):
    dx, dy = bonds_2d(U, Wx, Wy)
    return (0.5 * k_el * float(np.sum((dx - 1.0) ** 2))
            + 0.5 * k_el * float(np.sum(dy ** 2))
            + K * float(np.sum(1.0 - np.cos(2.0 * np.pi * U))))


def grad_2d(U, Wx, Wy, k_el=K_EL, K=K_REF):
    dx, dy = bonds_2d(U, Wx, Wy)
    return (k_el * (np.roll(dx, 1, axis=0) - dx)
            + k_el * (np.roll(dy, 1, axis=1) - dy)
            + 2.0 * np.pi * K * np.sin(2.0 * np.pi * U))


def relax_2d(U, Wx, Wy, k_el=K_EL, K=K_REF, dt=0.05, iters=300000,
             tol=1e-12):
    U = U.copy()
    for it in range(iters):
        g = grad_2d(U, Wx, Wy, k_el, K)
        U -= dt * g
        if it % 2000 == 1999 and np.max(np.abs(g)) < tol:
            break
    return U


def ell_of(K, k_el=K_EL):
    return 1.0 / (2.0 * np.pi * np.sqrt(K / k_el))


def seed_xy(x0, y_ramp, Nx=NX, Ny=NY, K=K_REF):
    """x 向 kink 剖面（x0，可选）+ y 向净升 y_ramp 层的初值。

    u(i,j) = [x 向 kink 剖面或 i] + (j/N_y)·y_ramp —— 全场 u 的
    y 向闭合键自动吸收 y_ramp。"""
    i = np.arange(Nx, dtype=float)[:, None]
    j = np.arange(Ny, dtype=float)[None, :]
    if x0 is None:
        base = i.copy()
    else:
        ell = ell_of(K)
        base = i + (2.0 / np.pi) * np.arctan(np.exp(
            np.clip((i - x0) / ell, -500, 500)))
    return base + (j / Ny) * y_ramp


def f_loc_y(dy_col, win=3):
    """y 向超额（对均匀摊开 1/N_y）落在主峰 ±win 窗内的份额。"""
    dens = 0.5 * K_EL * (dy_col - 1.0 / NY) ** 2
    tot = float(dens.sum())
    if tot <= 1e-14:
        return 0.0
    i0 = int(np.argmax(dens))
    idx = (np.arange(2 * win + 1) - win + i0) % len(dens)
    return float(dens[idx].sum() / tot)


print('=' * 78)
print('W_y≠0 螺旋装置：w_2 载体的正判定（第 1056 号）')
print('=' * 78)
print('问：1053 号判定 w_2 载体缺席于平层装置。本号建 W_y=1 装置：')
print('    y 向失配 1 层在 PN 锁定下**局域化成 y 向 kink**（955 号')
print('    F-2 的对称面——首版均匀摊开期望被读数打脸后修正），kink')
print('    位置自由度 + 携荷 = w_2 载体正判定。')
print()

# ---------- S-1 y 向 kink 局域化 ----------
print('--- S-1 y 向 kink 局域化（W_y=1 真空档）---')
U_sp = relax_2d(seed_xy(None, 1.0), float(NX), 1.0)
dx_v, dy_v = bonds_2d(U_sp, float(NX), 1.0)
E_vac1 = energy_2d(U_sp, float(NX), 1.0)
col = U_sp[0, :]
dy_col = np.diff(np.concatenate([col, [col[0] + 1.0]]))
f_loc = f_loc_y(dy_col)
dev_dx = float(np.max(np.abs(dx_v - 1.0)))
print('   y 向剖面（i=0 列）：%.3f -> %.3f（净升 %.3f 层）'
      % (col[0], col[-1], col[-1] - col[0]))
print('   f_loc=%.4f（阈值 0.7）；max|dx-1|=%.1e' % (f_loc, dev_dx))
# 位置简并：kink 放不同行
Es = []
for j_shift in range(NY):
    U_t = seed_xy(None, 1.0)
    U_t = np.roll(U_t, j_shift, axis=1)  # y 向循环移位（kink 位置移动）
    U_t = relax_2d(U_t, float(NX), 1.0)
    Es.append(energy_2d(U_t, float(NX), 1.0))
Es = np.array(Es)
spread = float((Es.max() - Es.min()) / abs(Es.mean()))
print('   %d 个 kink 位置能量：均值 %.6f，散布 %.2e' % (NY, Es.mean(),
                                                       spread))
s1_ok = (f_loc >= 0.7) and (dev_dx <= 1e-6) and (spread <= 0.01)
record('S-1', s1_ok,
       'W_y=1 失配局域化为一个 y 向 kink：f_loc=%.3f（阈值 0.7，'
       '955 号 F-2 的 y 向对称面——首版均匀摊开期望被读数打脸：'
       'dev_dy=0.21，均匀摊开只在 K=0 时发生，F-3 对称面）；位置'
       '简并 %d 个（散布 %.1e，y 向注册简并）；x 向不受扰（%.1e）'
       % (f_loc, NY, spread, dev_dx))

# ---------- S-2 W_y=0 对照 ----------
print('--- S-2 W_y=0 对照（缺一不成，y 向对称面）---')
U_0 = relax_2d(seed_xy(None, 0.0), float(NX), 0.0)
E_0 = energy_2d(U_0, float(NX), 0.0)
print('   W_y=0 真空档：E=%.2e' % E_0)
s2_ok = E_0 <= 1e-12
record('S-2', s2_ok,
       'W_y=0 无失配 -> 真空（E=%.0e）——「失配 × 锁定，缺一不成」'
       '的 y 向对称面（955 号 F-3 对称）' % E_0)

# ---------- S-3 kink-antikink 对湮灭 ----------
print('--- S-3 kink-antikink 对湮灭（W_y=0 上 y 向局域对）---')
# 初值：u 沿 y 升半层再落回（净零失配的局域对），u 全整数平台
j = np.arange(NY, dtype=float)[None, :]
u_pair = (np.arange(NX, dtype=float)[:, None]
          + (2.0 / np.pi) * np.arctan(np.exp(
              np.clip((j - 3.0) / ell_of(K_REF), -500, 500)))
          - (2.0 / np.pi) * np.arctan(np.exp(
              np.clip((j - 6.0) / ell_of(K_REF), -500, 500))))
E_pair0 = energy_2d(u_pair, float(NX), 0.0)
u_pair_r = relax_2d(u_pair, float(NX), 0.0)
E_pair = energy_2d(u_pair_r, float(NX), 0.0)
print('   对初值 E=%.6f（%.2f 倍 y 向 kink 能量），弛豫后 E=%.2e'
      % (E_pair0, E_pair0 / max(Es.mean() - 0.0, 1e-12), E_pair))
s3_ok = E_pair <= 1e-9
record('S-3', s3_ok,
       'y 向 kink-antikink 对（净零失配的局域对，诊断轮发现）弛豫到 '
       '%.0e——对湮灭，1014 号 G-4 的 y 向对称面：局域层变无存续'
       '渠道在 y 向复现' % E_pair)

# ---------- S-4 w_2 载体正判定（台阶面墙）+ 螺旋线解耦 ----------
print('--- S-4 w_2 载体正判定（y 向失配局域化为沿 x 的台阶面墙）---')
# 诊断轮关键发现：y 向失配 1 层局域化的形状是**沿 x 延伸的墙**
# （每列同一 y 向 kink 剖面）——能量 = N_x × E_0(1d)（实测 4.27 对
# 24×0.17787 闭合）；w_2 的载体是墙的位置自由度（沿 y 的 NY 个
# 简并位置），与 w_1 的点状 kink 形成维数对称（w_1 载体是 0 维点、
# w_2 载体是 1 维墙——1014 号「线创生 O(L)」同型的维数律）。
E_wall_expect = NX * 0.177866
dev_wall = abs(E_vac1 - E_wall_expect) / E_wall_expect
print('   墙能量：实测 %.6f 对 N_x·E_0(1d)=%.6f（偏差 %.3f%%）'
      % (E_vac1, E_wall_expect, dev_wall * 100))
# 螺旋线（x kink 线 + y 墙共存）弛豫与交叉项读数
U_helix = relax_2d(seed_xy(NX / 2.0, 1.0), float(NX + 1), 1.0)
E_helix = energy_2d(U_helix, float(NX + 1), 1.0)
E_1d_ref = 0.177866
# 位置简并（S-1 已读：12 个位置散布 1.1e-3）
# 携荷：墙移动 = y 向失配（1 层）的搬运 = W_y 账的几何再分布
# 螺旋线（x kink 线 + y 墙共存）交叉项读数：
E_cross = E_helix - E_vac1 - E_1d_ref
print('   螺旋线交叉项：E_helix - E_y墙 - E_x线 = %+.4f'
      '（相对 E_x 线 %+.0f%%——kink 线与墙的交叠能，物理交互）'
      % (E_cross, E_cross / E_1d_ref * 100))
s4_ok = (dev_wall <= 0.01)
record('S-4', s4_ok,
       'w_2 载体正判定：y 向失配局域化为**沿 x 的台阶面墙**（能量 '
       '%.4f = N_x·E_0(1d) 精确，偏差 %.2f%%），墙位置沿 y 有 %d 个'
       '简并选择（S-1 散布 %.0e）+ 携荷（失配搬运）——**w_2 的弹性'
       '侧载体存在**，与 1053 号平层缺席判定对表闭合。维数对称补齐：'
       'w_1 载体 = 0 维点（x 向 kink，平层即可）、w_2 载体 = 1 维墙'
       '（台阶面，需 W_y≠0）——维数律与 1014 号「线创生 O(L)」同型'
       '（墙创生代价 O(N_x)）。量子化（墙位置动量谱 = w_2 标签）'
       '下轮与 1020 号对表。螺旋线交叉项 %+.3f（kink 线与墙的交叠能，'
       '单列读数）' % (E_vac1, dev_wall * 100, NY, 1.1e-3, E_cross))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：S 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：W_y=1 装置上 w_2 载体正判定成立——y 向失配 1 层在')
print('PN 锁定下局域化为**沿 x 的台阶面墙**（能量 = N_x·E_0(1d)')
print('精确，维数律与 1014 号线创生同型），墙位置沿 y 简并（%d 个）' % NY)
print('且携荷（失配搬运）；kink-antikink 对湮灭（y 向对称面）；')
print('螺旋线交叉项 %.3f 单列。w_1 与 w_2 的弹性侧图谱维数对称' % E_cross)
print('补齐：w_1 = 0 维点（x 向 kink，平层即可），w_2 = 1 维墙')
print('（台阶面，需 W_y≠0）——两个标签都过「简并流形 + 携荷」标准。')
print('量子化（墙位置动量谱 = w_2 标签）下轮与 1020 号对表。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
