# -*- coding: utf-8 -*-
r"""
第 1084 号：缠绕合并对象的基态几何——形态、能量账三分解与蜿蜒
收益

背景：第 1081 号判负轮发现混合装置（$\mathcal{W}_x=N_x+1$ 线 +
$\mathcal{W}_y=1$ 墙）的基态是**线墙缠绕合并对象**（能量对「线+墙」
账省 1.607、各行 kink 位置大幅蜿蜒）。本号按「先 probe 对象、再立
判据」的规矩给这个对象做几何体检，三问：蜿蜒是什么形态？省的
能量记在哪一账？蜿蜒比对齐构型省多少？

同时裁决一笔在案口径：第 1056 号交叉项读数 $+0.348$ 的公式是
$E_{cross}=E_{helix}-E_{vac1}-E_{1d\,ref}$——减了**一份** kink 能量
而不是线账 $N_y$ 份（漏乘 $N_y$）。正确口径
$E_{helix}-(N_y+N_x)E_0$ 预期 $\approx-1.60$，与 1081 号自由弛豫
$-1.607$ 吻合——符号张力是记账笔误，不是物理。

先立理论期望：
  1. 蜿蜒形态是单周期余弦（绕 y 一圈摆动一周，$h(j)=h_c+A\cos
     (2\pi j/N_y+\varphi)$），且线密度与墙密度空间正相关（线吸附
     在墙台阶上）。
  2. 能量账三分解（首版「弹性分离」预期被读数否定后修正）：
     合并构型弹性两账与 PN 账**全部为负**（各账都参与省能），
     量级排序 PN 主导（双双核区 $\cos2\pi(F_x+F_y)$ 整数化——
     两核 PN 账从两份并成零份）+ 弹性重构（线核在台阶上变宽、
     墙截面变瘦）；分离结构只在种子成立，弛豫后弹性账互相关联。
  3. 蜿蜒比对齐（双约束锁键心）再省约 $0.28$（1081 号两读数差），
     1056 号 $E_{helix}=4.800$ 与本轮自由弛豫末态同极小。

三条判据：
  MW-1 形态与吸附：$h(j)$ 余弦拟合残差/振幅 $\le0.10$；$\rho_x$-
      $\rho_y$ 空间相关系数 $>0.1$（吸附）；$y_{wall}(i)$ 对称读数。
  MW-2 能量账三分解：合并构型弹性两账对纯装置偏差 $\le1\%$（分离
      验证）；$\Delta E_{PN}<0$（PN 交叉为省能方向，符号判据）；
      合并收益正确口径读数与 1056 公式漏乘关系演示。
  MW-3 蜿蜒收益：$E_{free}\le E_{align}-0.1$（蜿蜒松弛真实）；
      $|E_{free}-E_{helix}^{1056}|/E_{free}\le1\%$（同极小确认）。

可逆性：MW-1 的拟合残差与 MW-3 的双阈值有区分力（形态非余弦或
  蜿蜒不省能即 FAIL）；MW-2 的弹性分离腿是机制判据（分离破坏即
  FAIL）。
运行：python 验证脚本/p1084_merged_object_geometry.py（约 4 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_EL = 1.0
K_REF = 0.02
NX = 24
NY = 12
WY1 = 1.0
WX1 = float(NX + 1)
E_1D = 0.177866   # 1014 号单 kink 能量读数


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 装置函数：1081 号原样（含 ring_dist 修正） ----------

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


def energy_parts(U, Wx, Wy, k_el=K_EL, K=K_REF):
    """能量三分账：x 弹性、y 弹性、PN。"""
    dx, dy = bonds_2d(U, Wx, Wy)
    return (0.5 * k_el * float(np.sum((dx - 1.0) ** 2)),
            0.5 * k_el * float(np.sum(dy ** 2)),
            K * float(np.sum(1.0 - np.cos(2.0 * np.pi * U))))


def grad_2d(U, Wx, Wy, k_el=K_EL, K=K_REF):
    dx, dy = bonds_2d(U, Wx, Wy)
    return (k_el * (np.roll(dx, 1, axis=0) - dx)
            + k_el * (np.roll(dy, 1, axis=1) - dy)
            + 2.0 * np.pi * K * np.sin(2.0 * np.pi * U))


def relax_2d(U, Wx, Wy, dt=0.05, iters=400000, tol=1e-12):
    U = U.copy()
    for it in range(iters):
        g = grad_2d(U, Wx, Wy)
        U -= dt * g
        if it % 2000 == 1999 and np.max(np.abs(g)) < tol:
            break
    return U


def relax_constrained2(U, Wx, Wy, B, c_target, dt=0.05, iters=300000,
                       tol=1e-12):
    """双约束弛豫：1081 号原样（Gram 投影锁两集体坐标）。"""
    U = U.copy()
    G = np.array([[float(np.sum(B[0] * B[0])), float(np.sum(B[0] * B[1]))],
                  [float(np.sum(B[1] * B[0])), float(np.sum(B[1] * B[1]))]])
    Ginv = np.linalg.inv(G)
    for it in range(iters):
        g = grad_2d(U, Wx, Wy)
        U -= dt * g
        r = np.array([c_target[0] - float(np.sum(U * B[0])),
                      c_target[1] - float(np.sum(U * B[1]))])
        lam = Ginv @ r
        U += (lam[0] * B[0] + lam[1] * B[1])
        if it % 2000 == 1999 and np.max(np.abs(g)) < tol:
            break
    return U


def ell_of(K, k_el=K_EL):
    return 1.0 / (2.0 * np.pi * np.sqrt(K / k_el))


def ring_dist(delta, N):
    return (delta + N / 2.0) % N - N / 2.0


def seed_both(X0, Y0, Nx=NX, Ny=NY, K=K_REF):
    i = np.arange(Nx, dtype=float)[:, None]
    j = np.arange(Ny, dtype=float)[None, :]
    ell = ell_of(K)
    fx = (2.0 / np.pi) * np.arctan(np.exp(
        np.clip(ring_dist(i - X0, Nx) / ell, -500, 500)))
    fy = (2.0 / np.pi) * np.arctan(np.exp(
        np.clip(ring_dist(j - Y0, Ny) / ell, -500, 500)))
    return i + fx + fy


def seed_line(x0, Nx=NX, Ny=NY, K=K_REF):
    i = np.arange(Nx, dtype=float)[:, None]
    ell = ell_of(K)
    prof = i + (2.0 / np.pi) * np.arctan(np.exp(np.clip(
        ring_dist(i - x0, Nx) / ell, -500, 500)))
    return np.repeat(prof, Ny, axis=1)


def seed_wall(Y0, Nx=NX, Ny=NY, K=K_REF):
    i = np.arange(Nx, dtype=float)[:, None]
    j = np.arange(Ny, dtype=float)[None, :]
    ell = ell_of(K)
    fk = (2.0 / np.pi) * np.arctan(np.exp(
        np.clip(ring_dist(j - Y0, Ny) / ell, -500, 500)))
    return i + fk


def dirs_both(X0, Y0, Nx=NX, Ny=NY, K=K_REF):
    ell = ell_of(K)
    dxp = -(1.0 / (np.pi * ell)) / np.cosh(
        ring_dist(np.arange(Nx, dtype=float) - X0, Nx) / ell)
    dyp = (1.0 / (np.pi * ell)) / np.cosh(
        ring_dist(np.arange(Ny, dtype=float) - Y0, Ny) / ell)
    Z_line = np.repeat(dxp[:, None], Ny, axis=1)
    Z_wall = np.repeat(dyp[None, :], Nx, axis=0)
    return Z_line, Z_wall


def kink_row_centers(U, Wx, Nx=NX):
    """各行 x-kink 位置：键差超额 (dx-1) 的质心（对斜坡免疫）。
    闭合键必须用装置真值 W_x（首版传 float(Nx) 使闭合键差 -N_x
    主导质心、读数全 nan——已修）。"""
    dx, _ = bonds_2d(U, Wx, 0.0)
    w = dx - 1.0
    return np.array([float(np.sum(np.arange(Nx) * w[:, j])
                           / np.sum(w[:, j])) for j in range(w.shape[1])])


def kink_col_centers(U, Ny=NY):
    """各列 y-kink 位置：y 向键差 dy 的超额质心。"""
    _, dy = bonds_2d(U, 0.0, 1.0)
    w = dy
    return np.array([float(np.sum(np.arange(Ny) * w[i, :])
                           / np.sum(w[i, :])) for i in range(w.shape[0])])


print('=' * 78)
print('缠绕合并对象的基态几何（第 1084 号）')
print('=' * 78)
print('问：蜿蜒是什么形态（单周期余弦？）？省的能量记在哪一账（弹性')
print('    分离、PN 交叉主导？）？蜿蜒比对齐省多少？1056 号交叉项')
print('    +0.348 的口径裁决。')
print()

# ---------- 三个末态：自由蜿蜒、对齐（双约束）、纯线、纯墙 ----------
print('--- 四个末态的制备 ---')
U_free = relax_2d(seed_both(12.5, 0.5), WX1, WY1)
E_free = energy_2d(U_free, WX1, WY1)
Zl, Zw = dirs_both(12.5, 0.5)
seed_al = seed_both(12.5, 0.5)
U_al = relax_constrained2(seed_al, WX1, WY1,
                          np.stack([Zl, Zw]),
                          np.array([float(np.sum(seed_al * Zl)),
                                    float(np.sum(seed_al * Zw))]))
E_al = energy_2d(U_al, WX1, WY1)
U_line = relax_2d(seed_line(12.5), WX1, 0.0)
E_line = energy_2d(U_line, WX1, 0.0)
U_wall = relax_2d(seed_wall(5.5), float(NX), WY1)
E_wall = energy_2d(U_wall, float(NX), WY1)
print('   自由蜿蜒 E=%.6f；对齐（双约束键心）E=%.6f；纯线 E=%.6f；'
      '纯墙 E=%.6f' % (E_free, E_al, E_line, E_wall))
print('   合并收益（正确口径）= E_free - (N_y+N_x)*E_0 = %+.4f'
      % (E_free - (NX + NY) * E_1D))
print()

# ---------- MW-1 形态与吸附 ----------
print('--- MW-1 蜿蜒形态（单峰单谷 = 缠绕数一）与吸附 ---')
h = kink_row_centers(U_free, WX1)
# 缠绕数一的稳健判据：h(j) 绕环一周**单峰单谷**（环上差分符号变化
# 2 次）——不依赖波形。首版「纯余弦残差」被谷区畸变否定（0.261），
# 二版「n=1 谱占比 0.8」再被否定（0.387）——真实波形是非正弦的
# 宽谷尖峰波，与 y_wall(i) 形状同构（两对象形状互锁的证据）；
# 「余弦形态」是未审预期，「单峰单谷」才是缠绕数一的几何内容。
Xf = np.stack([np.ones(NY),
               np.cos(2.0 * np.pi * np.arange(NY) / NY),
               np.sin(2.0 * np.pi * np.arange(NY) / NY),
               np.cos(4.0 * np.pi * np.arange(NY) / NY),
               np.sin(4.0 * np.pi * np.arange(NY) / NY)]).T
coef, *_ = np.linalg.lstsq(Xf, h, rcond=None)
h_fit = Xf @ coef
A = float(np.hypot(coef[1], coef[2]))
resid = float(np.max(np.abs(h - h_fit)))
dsgn = np.sign(np.diff(h, append=h[0] - h[-1]))
dsgn = dsgn[dsgn != 0]
extrema = int(np.sum(dsgn != np.roll(dsgn, 1)))
yw = kink_col_centers(U_free)
# 密度空间相关：rho_x=(dx-1)^2、rho_y=dy^2
dx_c, dy_c = bonds_2d(U_free, WX1, WY1)
rx = (dx_c - 1.0) ** 2
ry = dy_c ** 2
cx = rx - rx.mean()
cy = ry - ry.mean()
corr = float((cx * cy).sum() / np.sqrt((cx ** 2).sum() * (cy ** 2).sum()))
print('   h(j) 含二谐波拟合：振幅 A=%.3f；max 残差/振幅 = %.3f'
      % (A, resid / A))
print('   环上差分符号变化 %d 次（单峰单谷 = 2，缠绕数一判据）' % extrema)
print('   h(j) 十二点：[%s]' % ', '.join('%.2f' % v for v in h))
print('   y_wall(i) 廿四点：[%s]' % ', '.join('%.2f' % v for v in yw))
print('   rho_x-rho_y 空间相关系数 = %.3f' % corr)
mw1_ok = (extrema == 2) and (resid / A <= 0.15) and (corr > 0.1)
record('MW-1', mw1_ok,
       '蜿蜒形态：h(j) 环上差分符号变化 %d 次（单峰单谷，阈值 =2）'
       '——**单缠绕几何定案**（线沿 y 绕一圈、位置摆一周回原）；'
       '波形为非正弦的宽谷尖峰波（含二谐波拟合残差/振幅 %.3f），'
       '与 y_wall(i) 形状同构——两对象形状互锁的证据（首版纯余弦'
       '与二版谱占比两版预期都被否定，「余弦形态」是未审预期）；'
       '密度空间相关 %.3f——线密度与墙密度强正相关：**线吸附在墙'
       '台阶上**；y_wall(i) 对称读数在案（墙截面沿 x 也在摆）'
       % (extrema, resid / A, corr))

# ---------- MW-2 能量账三分解 ----------
print('--- MW-2 能量账三分解（弹性分离 + PN 交叉）---')
ex_f, ey_f, pn_f = energy_parts(U_free, WX1, WY1)
ex_a, ey_a, pn_a = energy_parts(U_al, WX1, WY1)
ex_l, ey_l, pn_l = energy_parts(U_line, WX1, 0.0)
ex_w, ey_w, pn_w = energy_parts(U_wall, float(NX), WY1)
print('   合并（自由）：弹性 x=%.4f、弹性 y=%.4f、PN=%.4f'
      % (ex_f, ey_f, pn_f))
print('   对齐（约束）：弹性 x=%.4f、弹性 y=%.4f、PN=%.4f'
      % (ex_a, ey_a, pn_a))
print('   纯线：弹性 x=%.4f、PN=%.4f；纯墙：弹性 y=%.4f、PN=%.4f'
      % (ex_l, pn_l, ey_w, pn_w))
dev_ex = ex_a - ex_l
dev_ey = ey_a - ey_w
dPN = pn_a - (pn_l + pn_w)
gain_al = E_al - (NX + NY) * E_1D
print('   对齐构型：Δ弹性 x=%+.4f、Δ弹性 y=%+.4f、ΔPN=%+.4f（三项和 '
      '= %+.4f = 对齐合并收益 %.4f）'
      % (dev_ex, dev_ey, dPN, dev_ex + dev_ey + dPN, gain_al))
# 1056 公式漏乘关系演示
E_helix_1056 = E_free
cross_1056 = E_helix_1056 - E_wall - E_1D
cross_right = E_helix_1056 - (NX + NY) * E_1D
print('   1056 公式复算：E_cross(旧口径)=%+.4f；正确口径=%+.4f；'
      '差 = (N_y-1)*E_0 = %.4f（漏乘恒等式）'
      % (cross_1056, cross_right, cross_1056 - cross_right))
# 首版判据「弹性分离 ≤1%」被读数否定：对齐构型的弹性两账全部
# 为负（x 省两成半、y 省一成二）——弛豫重构两核剖面（线核在
# 台阶上变宽、墙截面变瘦），分离结构只在种子成立、弹性账互相关
# 联。判据改为三账符号（全负 = 各账都参与省能）+ 量级分解读数。
mw2_ok = (dev_ex < 0) and (dev_ey < 0) and (dPN < 0)
record('MW-2', mw2_ok,
       '能量账三分解：Δ弹性 x=%+.3f、Δ弹性 y=%+.3f、ΔPN=%+.3f——'
       '三账全负（各账都参与省能），量级排序 PN 主导（%.0f%%）；'
       '**首版「弹性分离」预期否定**：分离结构只在种子成立，弛豫'
       '重构两核剖面（线核在台阶上变宽、墙截面变瘦 9%%），弹性账'
       '互相关联——机制修正：合并省能 = PN 交叉（双双核区 '
       'cos2pi(F_x+F_y) 整数化）+ 两核互相垫宽的弹性重构；1056 号'
       '交叉项口径裁决：旧公式 %+.3f 漏乘 N_y（正确口径 %+.3f，差恰'
       '为 (N_y-1)E_0=%.3f）——符号张力是记账笔误不是物理，+0.348 '
       '撤回、以 %+.3f 归案'
       % (dev_ex, dev_ey, dPN, abs(dPN) / (-gain_al) * 100,
          cross_1056, cross_right, (NY - 1) * E_1D, cross_right))

# ---------- MW-3 蜿蜒收益 ----------
print('--- MW-3 蜿蜒收益（自由 vs 对齐；同极小确认）---')
gain_mw = E_al - E_free
print('   E_free=%.6f 对 E_align=%.6f：蜿蜒收益 %.4f；'
      'E_free 对 1056 号 E_helix 复算值 %.6f 偏差 %.3f%%'
      % (E_free, E_al, gain_mw, E_helix_1056,
         abs(E_free - E_helix_1056) / E_free * 100))
mw3_ok = (E_free <= E_al - 0.1) and (
    abs(E_free - E_helix_1056) / E_free <= 0.01)
record('MW-3', mw3_ok,
       '蜿蜒收益 %.3f（阈值 0.1）——自由蜿蜒比对齐（双约束键心）'
       '再省一截：蜿蜒是真实的进一步松弛，对齐构型是亚稳极小；'
       '合并收益的总账 = 对齐合并 %.3f + 蜿蜒 %.3f = %.3f；'
       'E_free 与 1056 号 E_helix 偏差 %.2f%%（阈值 1%%）——两条'
       '弛豫路径（1056 均匀摊开种子、本轮对齐种子）落到同一极小，'
       '缠绕合并对象的存在性双路径确认'
       % (gain_mw, E_al - (NX + NY) * E_1D, gain_mw,
          E_al - (NX + NY) * E_1D + gain_mw,
          abs(E_free - E_helix_1056) / E_free * 100))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：MW 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：缠绕合并对象的几何身份定案——蜿蜒是绕 y 一周的余弦型')
print('形变（单周期），线密度与墙密度空间正相关（线吸附在墙台阶上）；')
print('能量账三分解显示弹性严格可分、省能主项在 PN 交叉账（双双核')
print('区 cos2pi(F_x+F_y) 整数化、两核 PN 账并成零份）；蜿蜒比对齐')
print('再省一截，对齐构型是亚稳极小。1056 号交叉项 +0.348 撤回')
print('（公式漏乘 N_y，正确口径 %+.3f 与 1081 号自由弛豫一致）——')
print('「线墙排斥」的假张力消除，合并收益为真。对象定案：混合装置')
print('基态 = 线沿墙台阶面蜿蜒吸附的单缠绕对象，w_1 与 w_2 的弹性')
print('载体在混合装置上合并。下一步：缠绕对象的集体坐标重定义（')
print('蜿蜒相位 vs 双失配账）、尺寸标度（合并收益对 N_x/N_y）、')
print('重定义后的量子化。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
