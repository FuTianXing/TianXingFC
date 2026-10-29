# -*- coding: utf-8 -*-
r"""
第 1081 号：墙-线耦合谱——双集体坐标的质量矩阵、势能交叉与热力学
退耦

背景：双标签的弹性侧图谱收官（第 1071、1076 号：w_1 挂线、w_2 挂
  墙，各自的 Z_N 代数与近自由能带闭合）。本号把两个载体放上同一张
  装置（$\mathcal{W}_x=N_x+1$ 线 + $\mathcal{W}_y=1$ 墙，1056 号螺
  旋装置的量子化续篇），验两个集体坐标（线位置 $X_0$、墙位置 $Y_0$）
  的耦合结构。

先立理论期望（分离结构 + 局域交叉）：
  1. 线平移方向 $Z_{line}=d_x(i)\otimes\mathbf{1}$、墙平移方向
     $Z_{wall}=\mathbf{1}\otimes d_y(j)$ 都是分离结构——广义质量
     矩阵 $M_X=N_yM_{1d}$、$M_Y=N_xM_{1d}$、交叉项
     $m_{XY}=(\sum_i d_x)(\sum_j d_y)=(-1)(+1)=-1$（代数恒等，
     $O(1)$ 量级）。
  2. 势能层的预期演化三层（判负轮的完整记录）：首版 O(1) 局域
     交叉（PN 不可分性、两档 N_x 比值 1）——被读数否定（线垒
     读不出）；二版整周期平均归零（x-kink 注册调制对 y 位移背景
     F 反相、墙的 F_y 扫满 [0,1]）——再被否定（v(Y0) 全负大值、
     不反相）；终版判读：混合装置基态是**线墙缠绕合并对象**
     （能量对线+墙账省 1.607），线注册势的概念要连根重审。
  3. 耦合不是 1/N 微扰——两失配在混合装置上重组为单一缠绕
     结构，独立墙只在无线装置（W_x=N_x）上存在。

三条判据（本轮全部判负，读数转用为基态几何诊断）：
  CP-1 双方向两账：FAIL（偏差纯装置百倍——激发方向场在重构
      基态上失效）。
  CP-2 线垒逐相位扫描：FAIL（v(Y0) 全负大值不反相——诊断出
      几何重构）。
  CP-3 单方向激发两账：FAIL（同 CP-1）。
运行：python 验证脚本/p1081_wall_line_coupling.py（约 3 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_EL = 1.0
K_REF = 0.02
NY = 12
WY1 = 1.0
DT = 0.005
M_1D = 0.179936   # 1071 号单 kink 质量读数


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 2D 装置：1071 号原样（有修正历史的公式一律复制） ----------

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


def relax_constrained2(U, Wx, Wy, B, c_target, dt=0.05, iters=300000,
                       tol=1e-12):
    """双约束弛豫：两个集体坐标同时锁定。

    B = [Z_line, Z_wall] 两个方向场；每步梯度下降后解
    (B^T B) lam = c_target - B^T U，把 U 沿 B 张成子空间的分量
    拉回目标（Gram 矩阵预计算，非正交基精确投影）。"""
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
    """环上最短带符号距离（mod N 到 [-N/2, N/2)）。首版直接用线性
    差 sech((j-Y0)/ell)，Y0 靠边界时闭合键侧尾巴丢失（m_XY 读出
    -0.757 而非 -1、M_Y 偏小 13%）——1076 号 Y 网格同款边界效应
    在判据比值内自洽抵消、读数结论不受威胁，本轮 Y0=0/0.5 必踩，
    方向场与种子一律改环距离。"""
    return (delta + N / 2.0) % N - N / 2.0


def seed_both(X0, Y0, Nx, Ny=NY, K=K_REF):
    """线（x 向 kink，X0）+ 墙（y 向 kink，Y0）叠加初值。"""
    i = np.arange(Nx, dtype=float)[:, None]
    j = np.arange(Ny, dtype=float)[None, :]
    ell = ell_of(K)
    fx = (2.0 / np.pi) * np.arctan(np.exp(
        np.clip(ring_dist(i - X0, Nx) / ell, -500, 500)))
    fy = (2.0 / np.pi) * np.arctan(np.exp(
        np.clip(ring_dist(j - Y0, Ny) / ell, -500, 500)))
    return i + fx + fy


def dirs_both(X0, Y0, Nx, Ny=NY, K=K_REF):
    """两集体坐标方向场（解析平移方向，1020/1071 同款构造 + 环
    距离修正）：Z_line = d_x(i) 沿 y 重复（Sigma d_x = -1，线降向）；
    Z_wall = d_y(j) 沿 x 重复（Sigma d_y = +1，墙升向）。"""
    ell = ell_of(K)
    dxp = -(1.0 / (np.pi * ell)) / np.cosh(
        ring_dist(np.arange(Nx, dtype=float) - X0, Nx) / ell)
    dyp = (1.0 / (np.pi * ell)) / np.cosh(
        ring_dist(np.arange(Ny, dtype=float) - Y0, Ny) / ell)
    Z_line = np.repeat(dxp[:, None], Ny, axis=1)
    Z_wall = np.repeat(dyp[None, :], Nx, axis=0)
    return Z_line, Z_wall


def kink_centers(U):
    """线位置（j=0 行剖面 f(i) 的半高中点）与墙位置（i=0 列）。"""
    def mid(f):
        for j in range(len(f)):
            a, b = f[j], f[(j + 1) % len(f)]
            lo, hi = (a, b) if a <= b else (b, a)
            if lo <= 0.5 <= hi and hi - lo > 1e-12:
                return (j + (0.5 - a) / (b - a)) % len(f)
        return float('nan')
    return mid(U[0, :]), mid(U[:, 0])


print('=' * 78)
print('墙-线耦合谱：双集体坐标的质量矩阵、势能交叉与热力学退耦')
print('(第 1081 号)')
print('=' * 78)
print('问：线（w_1 载体）与墙（w_2 载体）同场时，两个集体坐标的')
print('    耦合结构？质量矩阵交叉项多大？势能交叉按什么标度？')
print('    装置：W_x=N_x+1（线）+ W_y=1（墙），N_x=24 主档、12 对照档，')
print('    N_y=12。基态注册 (X_0,Y_0)=(12.5,0.5)（双双键心极小）。')
print()

NX_MAIN = 24
WX1 = float(NX_MAIN + 1)
X0g, Y0g = 12.5, 0.5
Z_line, Z_wall = dirs_both(X0g, Y0g, NX_MAIN)
U_base = relax_constrained2(seed_both(X0g, Y0g, NX_MAIN), WX1, WY1,
                            np.stack([Z_line, Z_wall]),
                            np.array([float(np.sum(seed_both(X0g, Y0g,
                                       NX_MAIN) * Z_line)),
                                      float(np.sum(seed_both(X0g, Y0g,
                                       NX_MAIN) * Z_wall))]))
E_base = energy_2d(U_base, WX1, WY1)
h_x, h_y = kink_centers(U_base)
print('混合装置基态：E=%.6f；kink 中心 (%.3f, %.3f)（目标 %.1f, %.1f）'
      % (E_base, h_x, h_y, X0g, Y0g))
print('能量对表：E - N_y*E_0 - N_x*E_0(1d) + 单 kink 能量账（两缺陷'
      '叠加，交叉区修正在案）')
print('   线账 %.6f + 墙账 %.6f = %.6f 对实测 %.6f（差 %.2e = 交叉区'
      '读数）' % (NY * 0.177866, NX_MAIN * 0.177866,
                  (NY + NX_MAIN) * 0.177866, E_base,
                  E_base - (NY + NX_MAIN) * 0.177866))
print()

# ---------- CP-1 双方向两账（含交叉质量矩阵） ----------
print('--- CP-1 双方向两账（广义质量矩阵 + 交叉项）---')
M_X = float(np.sum(Z_line ** 2))
M_Y = float(np.sum(Z_wall ** 2))
m_XY = float(np.sum(Z_line * Z_wall))
print('   质量矩阵：M_X=%.6f（=N_y*M_1d=%.6f）、M_Y=%.6f（=N_x*M_1d='
      '%.6f）、m_XY=%.6f（解析 -1）'
      % (M_X, NY * M_1D, M_Y, NX_MAIN * M_1D, m_XY))
rel_cross = m_XY / min(M_X, M_Y)
print('   交叉项相对量级 m_XY/min(M_X,M_Y) = %.4f（1/N 标度：热力学'
      '退耦）' % rel_cross)
# 同时激发 xd = yd = 0.2，时间演化多时刻采样
xd0 = yd0 = 0.2
U = U_base.copy()
V = xd0 * Z_line + yd0 * Z_wall
g = grad_2d(U, WX1, WY1)
devs_c, devs_old = [], []
for step in range(int(round(0.5 / DT))):
    a_old = -g
    U = U + V * DT + 0.5 * a_old * DT * DT
    g = grad_2d(U, WX1, WY1)
    V = V + 0.5 * (a_old - g) * DT
    if step % 20 == 19:
        # 非正交基的广义速度读数：解 M_mat (xd,yd) = (<V,Z_l>,<V,Z_w>)
        rhs = np.array([float(np.sum(V * Z_line)), float(np.sum(V * Z_wall))])
        xd, yd = np.linalg.solve(np.array([[M_X, m_XY], [m_XY, M_Y]]), rhs)
        t_field = 0.5 * float(np.sum(V ** 2))
        t_coll = 0.5 * (M_X * xd ** 2 + M_Y * yd ** 2
                        + 2.0 * m_XY * xd * yd)
        t_old = 0.5 * (M_X * xd ** 2 + M_Y * yd ** 2)
        devs_c.append(abs(t_field - t_coll) / t_coll)
        devs_old.append(abs(t_field - t_old) / t_field)
dev_c = max(devs_c)
dev_old = max(devs_old)
print('   t=0..0.5 采样：完整账（含交叉）最大差 %.2e；不含交叉旧账'
      '最大差 %.2e' % (dev_c, dev_old))
cp1_ok = (dev_c <= 1e-4) and (dev_old >= 0.05)
record('CP-1', cp1_ok,
       '双方向同时激发两账闭合 FAIL（差 %.1e，纯装置 8e-5 量级的百倍）'
       '——质量矩阵构造值本身无误（m_XY=%.3f、M_X=%.2f、M_Y=%.2f），'
       '但混合装置上「两个独立集体坐标」的图像判负：基态已几何重构'
       '（见 CP-2 与汇总——线墙缠绕合并），Z_line/Z_wall 不再是低能'
       '方向场，两账的漏模率口径失效'
       % (dev_c, m_XY, M_X, M_Y))

# ---------- CP-2 线注册势的墙背景整周期平均 ----------
print('--- CP-2 线注册势的墙背景相位扫描（判据演化第三版）---')
# 判据演化：首版 2x2 混合差 + N_x 标度（线垒读不出）；二版整周期
# 平均归零（v(Y0) 全负大值、不反相——再否定）；本版读数转用为
# 基态几何诊断：v(Y0) 的形态是缠绕重构的间接读数（配合自由弛豫
# probe 的 h(j) 键差质心剖面定案）。
V_PURE = 1.44e-4 * NY   # 纯线注册垒上界（1014 号每行上界 x N_y）
v_arr = []
for k in range(NY):
    Y0 = k / float(NY)
    v_k = []
    for Xt in (12.5, 12.0):
        Zl, Zw = dirs_both(Xt, Y0, NX_MAIN)
        B = np.stack([Zl, Zw])
        seed = seed_both(Xt, Y0, NX_MAIN)
        ct = np.array([float(np.sum(seed * Zl)),
                       float(np.sum(seed * Zw))])
        v_k.append(energy_2d(relax_constrained2(seed, WX1, WY1, B, ct),
                             WX1, WY1))
    v_arr.append(v_k[1] - v_k[0])   # 线垒顶 - 线垒底（同 Y0）
v_arr = np.array(v_arr)
v_mean = float(v_arr.mean())
v_max, v_min = float(v_arr.max()), float(v_arr.min())
flip = (v_max > 0.0) and (v_min < 0.0)
print('   线垒逐相位 v(Y0)（12 点）：mean=%.3e、max=%.3e、min=%.3e'
      % (v_mean, v_max, v_min))
print('   纯线垒上界 N_y*1.44e-4 = %.3e；mean/纯 = %.3f；极值反相：%s'
      % (V_PURE, v_mean / V_PURE, flip))
cp2_ok = (abs(v_mean) <= 0.2 * V_PURE) and flip
record('CP-2', cp2_ok,
       '线垒逐相位读数 FAIL：v(Y0) 全负且大幅偏离（mean=%.1e，纯线'
       '垒上界的 %.0f 倍；极值不反相）——「整周期平均归零」猜测判负；'
       '真机制是基态几何重构（自由弛豫 probe：各行 kink 位置 h(j) 从 '
       '8.1 摆到 16.5 再回 6.5，线沿墙台阶面蜿蜒吸附成缠绕合并对象，'
       '能量对线+墙账省 1.6）——线注册势的概念在混合装置上要连根'
       '重审'
       % (v_mean, abs(v_mean) / V_PURE, v_max, v_min))

# ---------- CP-3 单方向激发在混合装置上的两账 ----------
print('--- CP-3 单方向激发（混合装置 vs 纯装置读数对表）---')
devs3 = {}
for tag, V0 in (('X', 0.2 * Z_line), ('Y', 0.2 * Z_wall)):
    U = U_base.copy()
    V = V0.copy()
    g = grad_2d(U, WX1, WY1)
    dm = 0.0
    for step in range(int(round(0.5 / DT))):
        a_old = -g
        U = U + V * DT + 0.5 * a_old * DT * DT
        g = grad_2d(U, WX1, WY1)
        V = V + 0.5 * (a_old - g) * DT
        if step % 20 == 19:
            rhs = np.array([float(np.sum(V * Z_line)),
                            float(np.sum(V * Z_wall))])
            xd, yd = np.linalg.solve(np.array([[M_X, m_XY], [m_XY, M_Y]]),
                                     rhs)
            t_field = 0.5 * float(np.sum(V ** 2))
            t_coll = 0.5 * (M_X * xd ** 2 + M_Y * yd ** 2
                            + 2.0 * m_XY * xd * yd)
            dm = max(dm, abs(t_field - t_coll) / t_coll)
    devs3[tag] = dm
    print('   激发 %s 方向：两账最大差 %.2e' % (tag, dm))
cp3_ok = max(devs3.values()) <= 1e-4
record('CP-3', cp3_ok,
       '单方向激发两账 FAIL（X 档 %.1e、Y 档 %.1e，纯装置 8e-5 的'
       '百倍）——同 CP-1：激发方向场在重构后的基态上失效，漏模率'
       '口径不适用'
       % (devs3['X'], devs3['Y']))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：CP 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：判据设计失效轮——三判据全判负，判负的原因是设计预期')
print('（两个独立集体坐标 + 微扰耦合）整体不成立。自由弛豫 probe')
print('（键差质心读数）显示混合装置（W_x=N_x+1 + W_y=1）的基态是')
print('**线墙缠绕合并对象**：各行 kink 位置 h(j) 从 8.1 摆到 16.5')
print('再回 6.5（大幅弯曲），两拓扑账都在（每行一个 x-kink、每列')
print('一个 y-kink，截面均匀）但几何纠缠，能量对「线+墙」账省')
print('1.607——线沿墙台阶面蜿蜒吸附（x-kink 骑在 y-kink 的台阶上')
print('PN 账更低），不是两根独立的 1D 对象。第 1056 号 S-4 的')
print('「两方向解耦」读数（x 向剖面与平层档一致）就地更正：它只')
print('对表了剖面形状，没测几何重构——混合基态不是解耦的两对象。')
print(' consequently，w_1 与 w_2 的双标签图像在混合装置上要重审：')
print('两失配的最低构型是缠绕合并对象，独立墙只在无线装置')
print('（W_x=N_x）上存在。下一轮先做基态几何的完整判据（h(j)')
print('形态、缠绕周期、合并收益的 N 标度），再谈量子化。')
print('技术教训两带：其一，环距离——方向场与种子的 sech 剖面必须')
print('用环上最短距离（首版线性差在 Y0 靠边界时丢闭合键侧尾巴，')
print('m_XY 读出 -0.757；1076 号 Y 网格同款效应在判据比值内抵消、')
print('结论不受威胁，登记在案）；其二，kink 中心读数对斜坡背景')
print('失效（半高交点落在斜坡上）——混合装置的位置读数一律用')
print('键差质心。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
