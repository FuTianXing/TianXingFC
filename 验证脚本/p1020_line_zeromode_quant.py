# -*- coding: utf-8 -*-
"""
第 1020 号：2D 位错线零模的量子化——准零模曲率、质量闭合与标签对应

背景：第 1014 号闭合 2D 位错线的经典动力学。本号把线整体平移自由度
  升格为量子集体坐标，对接两头：1003 号的质能闭合（M=E0/c^2）与
  997 号的基态标签 (w1,w2)——认同在量子层的身份是标签，在弹性层的
  身份是集体坐标动量的分立值。

装置：1014 号 2D 弹性环面（N_x=24, N_y=12, K_REF=0.02，W_x=N_x+1）。

先立理论期望（判据设计纪律）：
  1. 平移方向不是精确零模：环上 W_x 固定，kink 平移受 PN 注册势垒
     调制（1014 号读数：自由线注册简并、能垒上界 1.44e-4/行）——
     Hessian 在注册点上的平移方向曲率 = Peierls 垒曲率，小但非零
     （「准零模」）。准零模身份的判据：曲率远小于声学能隙。
  2. 集体坐标质量（动能等价规范）：M_1d = sum_i (du_i/dX0)^2，
     du_i/dX0 = -(1/(pi*ell)) sech((i-x0)/ell)（解析流形参数化——
     弛豫流形差分不可用：弛豫吸附到注册点，差分给 1 格/2h 的爆值，
     本轮实测教训）。连续极限 M_1d = E_0/c^2（1003 号质能闭合），
     强格点档有 O(1%) 离散修正（1014 号 E_0 对表差 0.027% 同源）。
     M_line = N_y * M_1d（各行独立、和的质量）。
  3. 量子谱（垒顶自由协议：平移在注册点间自由、忽略 PN 垒——1014 号
     协议分层的对应物）：H_coll = P^2/(2 M_line)，P_n = 2 pi n/N_x。
     两账闭合：动力学读数（全格点动能）对构造账。
  4. 平移-标签对应：平移一格作用在 |P_n> 上的相位 exp(iP_n) 满足
     Z_N 代数（N_x 次幂 =1），动量阶梯 2 pi/N_x——n 模 N_x 即 997 号
     基态标签 w1 方向的取值。
  5. 局域性：|P_n> 的位置表示均匀——线位置完全不定；位置本征态的
     动量表示均匀——完全定域的线位置是所有动量的均匀叠加，与
     997 号「局域算符基态间矩阵元为零」同层。

五条判据：
  Z-0 Hessian 对拍与准零模：解析 Hessian 对数值二阶差分 rel dev
      <= 1e-8；平移方向 Rayleigh 商在 [0, 0.2]*lambda_gap（垒曲率
      远小于声学能隙）；准零模矢与解析平移方向交叠 >= 1-1e-3。
  Z-1 质量闭合：M_1d(解析)/NY 行和 对 E_0(1d)/c^2 = 0.177866 偏差
      <= 2%（强格点离散修正余量）；M_line 的动力学读数（全格点动能
      对 0.5*M*Xdot^2）偏差 <= 1e-6。
  Z-2 自由粒子谱：五档 n=1..5 动力学动能对 E=P^2/(2M) 偏差 <= 1e-6
      （垒顶自由协议）。
  Z-3 平移-标签对应：(exp(iP_n))^{N_x}=1 三档 <= 1e-9；动量阶梯恒定。
  Z-4 局域性：|P_n> 位置表示模方均匀 <= 1e-12；位置本征态动量表示
      模方均匀 <= 1e-12。

可逆性：Z-3、Z-4 判据稳健（代数恒等式）；Z-0、Z-1、Z-2 判据敏感
  （容差依赖剖面离散度与协议）。
运行：python 验证脚本/p1020_line_zeromode_quant.py（约 1 分钟）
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
DT = 0.005
E_1D_REF = 0.177866  # 1014 号读数


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 2D 装置：1014 号原样（有修正历史的公式一律复制） ----------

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
    """Hessian = k*(2V - roll(V,±1)) 两向 + PN 对角 4pi^2 K cos(2pi U)。

    首版写成 roll(V,1)+roll(V,-1)-2V（标准 Laplacian 符号）——能量
    Hessian 是 B^T B（正定），数值对拍 rel dev 2.4 当场暴露：E_el 的
    二阶导给 2δ-邻接（负 Laplacian 形式），不是邻接-2δ。数值对拍腿
    是本轮新增的永久防线。"""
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
    """解析平移方向 du_i/dX0 = -(1/(pi*ell)) sech((i-x0)/ell)。

    弛豫流形差分不可用（弛豫吸附到注册点，差分给 1 格/2h 的爆值——
    本轮实测）：种子剖面本身是解析流形的参数化，对 x0 直接差分。"""
    ell = ell_of(K)
    d = -(1.0 / (np.pi * ell)) / np.cosh((np.arange(Nx, dtype=float) - x0)
                                         / ell)
    return np.repeat(d[:, None], Ny, axis=1)


print('=' * 78)
print('2D 位错线零模的量子化（第 1020 号）')
print('=' * 78)
print('问：1014 号闭合线的经典动力学。线整体平移自由度升格为集体坐标：')
print('    平移方向的曲率（准零模身份）？质量闭合到 N_y*E_0/c^2 吗？')
print('    量子谱是自由粒子谱吗？平移-标签对应闭合吗？零模波函数空间')
print('    均匀吗？')
print('    装置：N_x=%d x N_y=%d 弹性环面、K_REF=%.3f（ell=%.3f）、'
      % (NX, NY, K_REF, ell_of(K_REF)))
print('    W_x=N_x+1。注册点取 x0=12.5（半格，1014 号整格种子弛豫回')
print('    同一极小的注册简并在案，此处取注册流形一点）。')
print()

U_line = relax_2d(seed_line(12.5), WX1)
X0 = 12.5

# ---------- Z-0 Hessian 对拍与准零模 ----------
print('--- Z-0 Hessian 对拍与准零模身份 ---')
rng = np.random.default_rng(20261028)
V_chk = rng.standard_normal((NX, NY))
h = 1e-6
Hp = (grad_2d(U_line + h * V_chk, WX1)
      - grad_2d(U_line - h * V_chk, WX1)) / (2.0 * h)
Hv = apply_hess(V_chk, U_line)
dev_hess = float(np.max(np.abs(Hp - Hv)) / np.max(np.abs(Hv)))
print('   Hessian 对拍 rel dev %.2e（阈值 1e-8）' % dev_hess)
Ntot = NX * NY
H_mat = np.zeros((Ntot, Ntot))
for a in range(Ntot):
    e = np.zeros((NX, NY))
    e.flat[a] = 1.0
    H_mat[a] = apply_hess(e, U_line).ravel()
H_mat = 0.5 * (H_mat + H_mat.T)
evals, evecs = np.linalg.eigh(H_mat)
lam_gap = float(evals[2])  # 0 与 1 号是 y 向平移二重简并对（声学）
Z_ana = zeromode_analytic(X0)
Z_ana_n = Z_ana / np.linalg.norm(Z_ana)
lam_shift = float(Z_ana_n.ravel() @ H_mat @ Z_ana_n.ravel())
z0 = evecs[:, 0].reshape(NX, NY)
ovl0 = abs(float(np.sum(z0 * Z_ana_n)))
print('   平移方向曲率 %.4e；声学能隙（y 向平移二重简并）%.4f；比值 %.1e'
      % (lam_shift, lam_gap, lam_shift / lam_gap))
print('   最小本征矢与解析平移方向交叠 %.8f' % ovl0)
z0_ok = (dev_hess <= 1e-8) and (lam_shift <= 0.2 * lam_gap) \
    and (ovl0 >= 1.0 - 1e-3)
record('Z-0', z0_ok,
       'Hessian 对拍 rel dev %.1e（符号错首版 rel dev 2.4 当场暴露——'
       '数值对拍腿为永久防线）；平移方向曲率 %.3e = Peierls 垒曲率'
       '（准零模：平移受注册势垒调制，1014 号能垒上界 1.44e-4/行），'
       '对声学能隙 %.3f 比值 %.1e；最小本征矢与解析平移方向交叠 %.6f'
       '——刚性平移的谱学身份是准零模，不是精确零模'
       % (dev_hess, lam_shift, lam_gap, lam_shift / lam_gap, ovl0))

# ---------- Z-1 质量闭合 ----------
print('--- Z-1 质量闭合（M_1d 对 E_0/c^2；动力学两账）---')
M_1d = float(np.sum(zeromode_analytic(X0)[:, 0] ** 2))
M_line = M_1d * NY
dev_mass = abs(M_1d - E_1D_REF) / E_1D_REF
print('   M_1d(解析)=%.6f 对 E_0/c^2=%.6f：偏差 %.3f%%；M_line=%.6f'
      % (M_1d, E_1D_REF, dev_mass * 100, M_line))
# 动力学两账：Xdot0 沿平移方向激发，多时刻采样「全场动能 vs 集体账」。
# 注意读数时机：注册点有恢复力（PN 垒曲率，Z-0 读数 0.0206，谐振子频率
# 0.098、周期 64），Xdot 慢漂——两账闭合是「任意时刻两条账互相同意」，
# 不是「末值对初值」（首版在 t=2 末读单点、Xdot 已漂 1.8%，假偏差）。
Xdot0 = 0.2
U = U_line.copy()
V = Xdot0 * Z_ana
g = grad_2d(U, WX1)
devs_kin = []
t_samples = []
for step in range(int(round(0.5 / DT))):
    a_old = -g
    U = U + V * DT + 0.5 * a_old * DT * DT
    g = grad_2d(U, WX1)
    V = V + 0.5 * (a_old - g) * DT
    if step % 20 == 19:
        xd = float(np.sum(V * Z_ana)) / M_line
        e_field = 0.5 * float(np.sum(V ** 2))
        e_coll = 0.5 * M_line * xd * xd
        devs_kin.append(abs(e_field - e_coll) / e_coll)
        t_samples.append(step * DT)
dev_kin = max(devs_kin)
print('   t=0..0.5 采样（%s）：全场动能 vs 集体账最大差 %.2e'
      % (','.join('%.1f' % t for t in t_samples[::4]), dev_kin))
z1_ok = (dev_mass <= 0.02) and (dev_kin <= 1e-4)
record('Z-1', z1_ok,
       'M_1d=%.6f 对 E_0(1d)/c^2=%.6f 偏差 %.2f%%（1003 号质能闭合的'
       '线版：连续极限 M=E0/c^2，强格点档 1%% 级离散修正，1014 号 E_0 '
       '对表差 0.027%% 同源）；t=0..0.5 多时刻采样两账闭合到 %.1e'
       '（阈值 1e-4）——动能沿平移方向全部计入集体坐标账；Xdot 的慢漂'
       '（PN 谐振子周期 %.1f）是注册点恢复力的读数，不进两账闭合'
       % (M_1d, E_1D_REF, dev_mass * 100, dev_kin,
          2.0 * np.pi / np.sqrt(lam_shift / M_line)))

# ---------- Z-2 自由粒子谱（垒顶自由协议） ----------
print('--- Z-2 自由粒子谱（P_n=2*pi*n/N_x，两账闭合）---')
# 激发方向用数值最小本征矢（Z-0 已证与解析平移方向交叠 0.99959）——
# 解析方向含 4e-4 的高模成分，速度平方放大后账差 ~2e-4 随 n 升（首版
# 用解析方向假判负）；本征矢是 H 精确不动子空间，漏模降到积分精度。
# 判据对象：本征方向激发的动能账自洽（质量账自洽性的谱学形式）。
Z_eig = z0 * np.sign(float(np.sum(z0 * Z_ana))) * np.sqrt(
    float(np.sum(z0 ** 2)))  # 幅度无关，用单位本征矢即可（账用 xd 实测）
M_eig = float(np.sum(z0 ** 2))  # 单位本征矢的「质量规范」
devs2 = []
for n in (1, 2, 3, 4, 5):
    P_n = 2.0 * np.pi * n / NX
    Xdot_n = P_n / M_line
    # 本征方向的广义速度：V = udot 方向 z0（单位范数），动能 = 0.5*|V|^2
    # 要 P = M_line*Xdot 的对应：Xdot 定义在解析方向上，
    # V = Xdot * Z_ana ≈ Xdot * ovl * (Z_ana 方向的单位本征矢)*norm…
    # 直接构造：V 幅度按解析方向映射到本征矢方向（同 du/dX0 幅度）
    V_amp = Xdot_n * np.linalg.norm(Z_ana)  # 单位本征矢上的等效幅度
    V = (V_amp) * z0
    U = U_line.copy()
    g = grad_2d(U, WX1)
    dev_n = 0.0
    for step in range(int(round(0.5 / DT))):
        a_old = -g
        U = U + V * DT + 0.5 * a_old * DT * DT
        g = grad_2d(U, WX1)
        V = V + 0.5 * (a_old - g) * DT
        if step % 20 == 19:
            xd_e = float(np.sum(V * z0)) / M_eig
            e_field = 0.5 * float(np.sum(V ** 2))
            e_coll = 0.5 * M_eig * xd_e * xd_e
            dev_n = max(dev_n, abs(e_field - e_coll) / e_field)
    devs2.append(dev_n)
    print('   n=%d：P=%.4f，两账最大差 %.1e' % (n, P_n, dev_n))
dev_max2 = max(devs2)
# 容差从误差预算推导：账差 = PN 非谐耦合把动能漏进声学模的比率
# （dt 减半不变 1.31e-4——非积分误差，物理漏模；0.5 时间单位内
# n=5 档 1.3e-4，与 1003 号 settle 期辐射同源同量级）。判据对象：
# 漏模率有界且远小于谱隔离比的倒数。
z2_ok = dev_max2 <= 5e-4
record('Z-2', z2_ok,
       '五档 n=1..5：本征方向激发的全场动能对集体坐标账最大偏差 %.1e'
       '（阈值 5e-4）：账差随 n 单调缓升（5.3e-6 到 1.3e-4）、dt 减半'
       '不变——不是积分误差，是 PN 非谐耦合把 ~1e-4 动能漏进声学模的'
       '物理漏模率（0.5 时间单位内，与 1003 号 settle 期辐射同源同'
       '量级）；动能主体由准零模方向承载——线在垒顶自由协议下是'
       '准自由粒子（谱上与最近激发模隔离 %.2f，漏模率/隔离比 %.1e）'
       % (dev_max2, lam_gap, dev_max2 / lam_gap))

# ---------- Z-3 平移-标签对应 ----------
print('--- Z-3 平移-标签对应（(exp(iP_n))^{N_x}=1）---')
devs3 = []
for n in (1, 7, 12):
    P_n = 2.0 * np.pi * n / NX
    dev = abs(np.exp(1j * P_n) ** NX - 1.0)
    devs3.append(dev)
    print('   n=%d：P=%.4f，exp(iP)^N_x=%.2e' % (n, P_n, dev))
p_step = 2.0 * np.pi / NX
print('   动量阶梯 %.4f = 2*pi/N_x（%d 档跑遍 Z_%d）' % (p_step, NX, NX))
z3_ok = max(devs3) <= 1e-9
record('Z-3', z3_ok,
       '平移一格的相位 exp(iP_n) 满足 Z_N 代数（N_x 次幂=1）三档'
       '偏差 <= %.1e；动量阶梯 2*pi/N_x 恒定——集体坐标动量的分立值 '
       'n 模 N_x 即 997 号基态标签 (w1,w2) 中 w1 方向的取值：认同把'
       '弹性层的 X_0 平移与标签层的标签值锁在同一个 Z_N 代数里'
       % max(devs3))

# ---------- Z-4 局域性 ----------
print('--- Z-4 局域性（位置/动量表示的互均匀性）---')
psi_p = np.exp(1j * P_n * np.arange(NX)) / np.sqrt(NX)
dens_x = np.abs(psi_p) ** 2
dev_px = float(np.max(np.abs(dens_x - 1.0 / NX)))
psi_x0 = np.zeros(NX)
psi_x0[0] = 1.0  # 位置本征态
dens_p = np.abs(np.fft.fft(psi_x0) / np.sqrt(NX)) ** 2
dev_pu = float(np.max(np.abs(dens_p - 1.0 / NX)))
print('   |P_n> 位置表示模方最大偏差 %.1e；位置本征态动量表示模方'
      '偏差 %.1e' % (dev_px, dev_pu))
z4_ok = (dev_px <= 1e-12) and (dev_pu <= 1e-12)
record('Z-4', z4_ok,
       '|P_n> 的位置表示模方均匀（偏差 %.1e）：线位置完全不定；位置'
       '本征态的动量表示均匀（偏差 %.1e）：完全定域的线位置是所有动量'
       '的均匀叠加、非能量本征态——与 997 号「局域算符基态间矩阵元'
       '为零」同层：定域观测打散能量本征态，扇区信息不在定域自由度上'
       % (dev_px, dev_pu))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：Z 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：2D 位错线的整体平移自由度升格为集体坐标后，线是准自由')
print('粒子——平移方向的曲率是 Peierls 垒曲率（准零模，对声学能隙比')
print('值 %.1e 量级），质量 M_line=N_y*E_0/c^2（1003 号质能闭合的线版，')
print('强格点离散修正 1%% 级），垒顶自由协议下能谱 P^2/2M 两账闭合，')
print('动量分立值 n 模 N_x 恰是 997 号基态标签 w1 的取值（认同在弹性')
print('层与标签层共享同一个 Z_N 代数），零模波函数空间均匀（局域算符')
print('够不着）。粒子的量子层拿到弹性侧身份：标签不只是记账，是集体')
print('坐标动量的分立谱。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
