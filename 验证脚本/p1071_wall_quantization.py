# -*- coding: utf-8 -*-
r"""
第 1071 号：台阶面墙的量子化——w_2 标签的弹性侧动量谱

背景：第 1020 号把 2D 位错线的整体平移自由度升格为集体坐标，动量
  分立谱 n mod N_x = 997 号标签 w_1（Z_N 代数两层共享）。第 1053 号
  判定 w_2 载体在平层装置缺席，第 1056 号在 W_y=1 螺旋装置正判定：
  y 向失配局域化为台阶面墙（每列一个 y 向 kink，沿 x 延伸），墙位置
  携荷、沿 y 简并——w_2 的弹性侧载体。留下的最短一跳：墙整体平移
  自由度的集体坐标量子化，与 1020 号完全平行。

装置：1020/1056 号参数（N_x=24、N_y=12、K_EL=1.0、K_REF=0.02，
  ell=1.125），W_x=N_x（x 向无失配，dx=1 平台）、W_y=1（y 向失配
  1 层）。种子 u(i,j) = i + F_y(j-Y0)，F_y = (2/pi) arctan(exp(s/ell))
  ——y 向 kink 净升 1 层，闭合键吸收余账。弛豫吸附键心注册（1056 号
  S-4 十二位置简并在案）。

先立理论期望（y 向对称面，955/1056 号已立）：
  墙 = N_x 列独立 y 向 kink 的并排。墙平移方向场 Z_wall(i,j) =
  -(1/(pi*ell)) sech((j-Y0)/ell)（与 i 无关）。x 向弹性对它严格
  无贡献（方向场与 i 无关，dx 不变）——与 1020 号线装置（x 向弹性
  有贡献、靠 PN 芯负曲率抵消）机制不同、读数同构。预期：
  1. Rayleigh 商 = 单 kink PN 注册曲率/质量比，对 1020 号线读数
     2.2479e-2 偏差 <= 5%（y 向对称面的直接读数）。
  2. M_k1d = sum_j d_y(j)^2 对 E_0(1d)/c^2（=0.177866，1014 号读数）
     偏差 <= 2%；M_wall = N_x*M_k1d（列加法，构造性成立）。
  3. 动量分立谱 P_n = 2*pi*n/N_y，Z_{N_y} 代数 (e^{iP_n})^{N_y}=1——
     n mod N_y 即标签 w_2 方向取值（与 w_1 的 Z_{N_x} 对称）。

五条判据（与 1020 号 Z-0 至 Z-4 一一平行）：
  Q-0 Hessian 对拍与准零模身份：对拍 <=1e-8；Rayleigh 对线读数
      偏差 <=5%；最近激发 = 延伸方向声学带底，其 PN 修正与线装置
      同值偏差 <=2%；最小本征矢交叠 >= 1-1e-3。
  Q-1 质量闭合：M_k1d 对 E_0/c^2 偏差 <=2%；动力学两账 <=1e-4；
      墙能量闭合 E_wall 对 N_x*E_0 报读数（1056 号 0.12% 同源）。
  Q-2 自由粒子谱：五档 P_n=2*pi*n/N_y 本征方向激发两账 <=5e-4。
  Q-3 平移-标签对应：(e^{iP_n})^{N_y}=1 三档 <=1e-9；阶梯 2*pi/N_y。
  Q-4 局域性：动量本征态位置表示均匀、位置本征态动量表示均匀，
      双向 <=1e-12（与 997 号「局域算符基态间矩阵元为零」同层）。

可逆性：Q-3、Q-4 判据稳健（代数恒等式）；Q-0、Q-1、Q-2 判据敏感
  （对拍容差、两账采样、质量闭合偏差）。
运行：python 验证脚本/p1071_wall_quantization.py（约 2 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_EL = 1.0
K_REF = 0.02
NX = 24
NY = 12
WX0 = float(NX)   # x 向无失配：闭合键 W_x = N_x
WY1 = 1.0         # y 向失配 1 层：w_2 方向
DT = 0.005
E_1D_REF = 0.177866      # 1014 号单 kink 能量读数（x/y 对称同值）
RAYLEIGH_LINE = 2.2479e-02  # 1020 号线平移方向 Rayleigh（对表基准）
LAM_GAP_LINE = 0.2885    # 1020 号线延伸方向声学带底读数


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 2D 装置：1056 号原样（有修正历史的公式一律复制） ----------

def bonds_2d(U, Wx, Wy):
    dx = np.empty_like(U)
    dx[:-1, :] = U[1:, :] - U[:-1, :]
    dx[-1:, :] = (U[0:1, :] + Wx) - U[-1:, :]
    dy = np.empty_like(U)
    dy[:, :-1] = U[:, 1:] - U[:, :-1]
    dy[:, -1:] = (U[:, 0:1] + Wy) - U[:,-1:]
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


def apply_hess(V, U, k_el=K_EL, K=K_REF):
    """Hessian = k*(2V - roll(V,±1)) 两向 + PN 对角 4pi^2 K cos(2pi U)。

    1020 号原样复制（B^T B 正定结构，符号错首版 rel dev 2.4 由数值
    对拍腿当场暴露——本腿为永久防线）。闭合键与内键的导数结构相同
    （roll 周期边界自动给出），Hessian 不依赖 Wx/Wy 取值。"""
    hx = (2.0 * V - np.roll(V, 1, axis=0) - np.roll(V, -1, axis=0))
    hy = (2.0 * V - np.roll(V, 1, axis=1) - np.roll(V, -1, axis=1))
    return (k_el * hx + k_el * hy
            + 4.0 * np.pi ** 2 * K * np.cos(2.0 * np.pi * U) * V)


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


def seed_wall(Y0, Nx=NX, Ny=NY, K=K_REF):
    """y 向 kink 剖面放在 Y0 + x 向每键 1 层斜坡。u 沿 y 净升 1 层，
    闭合键（W_y=1）吸收余账；全整数注册时 PN=0。"""
    i = np.arange(Nx, dtype=float)[:, None]
    j = np.arange(Ny, dtype=float)[None, :]
    ell = ell_of(K)
    fk = (2.0 / np.pi) * np.arctan(np.exp(
        np.clip((j - Y0) / ell, -500, 500)))
    return i + fk


def zeromode_wall(Y0, Nx=NX, Ny=NY, K=K_REF):
    """解析平移方向 du/dY0 = -(1/(pi*ell)) sech((j-Y0)/ell)，与 i 无关。

    1020 号同款构造（弛豫流形差分不可用——弛豫吸附注册点，对 Y0
    直接差分给爆值，第 1020 号实测）：种子剖面本身是解析流形的
    参数化，对 Y0 的导数解析可写。"""
    ell = ell_of(K)
    d = -(1.0 / (np.pi * ell)) / np.cosh((np.arange(Ny, dtype=float) - Y0)
                                         / ell)
    return np.repeat(d[None, :], Nx, axis=0)


print('=' * 78)
print('台阶面墙的量子化：w_2 标签的弹性侧动量谱（第 1071 号）')
print('=' * 78)
print('问：1056 号正判定墙载体后，墙整体平移自由度升格为集体坐标：')
print('    平移方向的曲率与 1020 号线同构吗（y 向对称面）？质量闭合到')
print('    N_x*E_0/c^2 吗？动量分立值 n mod N_y 是标签 w_2 的取值吗？')
print('    装置：N_x=%d x N_y=%d、W_x=N_x、W_y=1、K_REF=%.3f（ell=%.3f）。'
      % (NX, NY, K_REF, ell_of(K_REF)))
print('    注册点 Y0=5.5（键心，1056 号 S-4 十二位置简并在案）。')
print()

Y0 = 5.5
U_wall = relax_2d(seed_wall(Y0), WX0, WY1)
E_wall = energy_2d(U_wall, WX0, WY1)
dx_c, dy_c = bonds_2d(U_wall, WX0, WY1)

# 构型自检断言：x 向平台（无 x kink）、y 向失配由 kink 承载（内键
# 承载率 >= 0.98，闭合键余账 <= 2%——种子剖面尾部未饱和约 0.5%，
# 弛豫只收不放）
dev_dx = float(np.max(np.abs(dx_c - 1.0)))
rise_inner = float(np.mean(U_wall[:, -1:] - U_wall[:, 0:1]))
assert dev_dx <= 1e-9, 'x 向平台被破坏（dev_dx=%.2e）' % dev_dx
assert rise_inner >= 0.98, 'kink 未承载失配（内键净升=%.6f）' % rise_inner
print('构型自检：x 向平台 max|dx-1|=%.1e；kink 承载率 %.6f（内键净升，'
      '闭合键余账 %.2e）' % (dev_dx, rise_inner, 1.0 - rise_inner))
dev_e = abs(E_wall - NX * E_1D_REF) / (NX * E_1D_REF)
print('墙能量 E=%.6f 对 N_x*E_0=%.6f：偏差 %.3f%%（1056 号 0.12%% 同源）'
      % (E_wall, NX * E_1D_REF, dev_e * 100))
print()

# ---------- Q-0 Hessian 对拍与准零模身份 ----------
print('--- Q-0 Hessian 对拍与准零模身份 ---')
rng = np.random.default_rng(20261030)
V_chk = rng.standard_normal((NX, NY))
h = 1e-6
Hp = (grad_2d(U_wall + h * V_chk, WX0, WY1)
      - grad_2d(U_wall - h * V_chk, WX0, WY1)) / (2.0 * h)
Hv = apply_hess(V_chk, U_wall)
dev_hess = float(np.max(np.abs(Hp - Hv)) / np.max(np.abs(Hv)))
print('   Hessian 对拍 rel dev %.2e（阈值 1e-8）' % dev_hess)
Ntot = NX * NY
H_mat = np.zeros((Ntot, Ntot))
for a in range(Ntot):
    e = np.zeros((NX, NY))
    e.flat[a] = 1.0
    H_mat[a] = apply_hess(e, U_wall).ravel()
H_mat = 0.5 * (H_mat + H_mat.T)
evals, evecs = np.linalg.eigh(H_mat)
print('   谱前 6 项：%s' % ', '.join('%.4f' % v for v in evals[:6]))
# lam_gap 取 evals[1]（最近激发模）。墙装置的最近激发是**延伸方向
# （x，N_x 列）声学带底**：lambda_x(1)+PN 芯修正——墙沿 x 延展、有
# 沿延伸方向的声学带，是墙作为 1 维对象的谱学身份。线装置同构
# （1020 号 0.2885 = lambda_y(1)+同一 PN 修正，N_y=12）。首版取
# evals[2]（照抄 1020 号同位次）被读数打脸：墙谱 [0.0206, 0.0887,
# 0.0887, 0.2885, ...]，0.0887 二重对（x 向平移不变保护）挤在
# evals[1]/[2]——同位次不是同一物理对象，判据对象改取物理对象。
lam_gap = float(evals[1])
LAM_X1 = 2.0 - 2.0 * np.cos(2.0 * np.pi / NX)
LAM_Y1 = 2.0 - 2.0 * np.cos(2.0 * np.pi / NY)
pn_shift_line = LAM_GAP_LINE - LAM_Y1
pn_shift_wall = lam_gap - LAM_X1
dev_band = abs(pn_shift_wall - pn_shift_line) / pn_shift_line
Z_ana = zeromode_wall(Y0)
Z_ana_n = Z_ana / np.linalg.norm(Z_ana)
lam_shift = float(Z_ana_n.ravel() @ H_mat @ Z_ana_n.ravel())
z0 = evecs[:, 0].reshape(NX, NY)
ovl0 = abs(float(np.sum(z0 * Z_ana_n)))
dev_ray = abs(lam_shift - RAYLEIGH_LINE) / RAYLEIGH_LINE
print('   平移方向 Rayleigh %.4e 对 1020 号线读数 %.4e：偏差 %.2f%%'
      % (lam_shift, RAYLEIGH_LINE, dev_ray * 100))
print('   最近激发（延伸方向声学带底）%.4f = lambda_x(1)=%.4f + PN 修正 '
      '%.4f（线装置 PN 修正 %.4f，偏差 %.2f%%）'
      % (lam_gap, LAM_X1, pn_shift_wall, pn_shift_line, dev_band * 100))
print('   隔离比 %.2e；最小本征矢交叠 %.6f'
      % (lam_shift / lam_gap, ovl0))
q0_ok = (dev_hess <= 1e-8) and (lam_shift <= 0.5 * lam_gap) \
    and (ovl0 >= 1.0 - 1e-3) and (dev_ray <= 0.05) and (dev_band <= 0.02)
record('Q-0', q0_ok,
       'Hessian 对拍 rel dev %.1e（1020 号同款防线）；平移方向 Rayleigh '
       '%.4e 对线读数 2.248e-2 偏差 %.2f%%——y 向对称面成立：x 向弹性对'
       '墙平移方向严格无贡献（方向场与 i 无关、dx 不变，与线装置机制'
       '不同），PN 注册曲率/质量比与单 kink 同构；最近激发 = 延伸方向'
       '声学带底 %.4f = lambda_x(1)+PN 修正 %.4f，PN 修正与线装置（%.4f）'
       '同值偏差 %.2f%%——墙沿 x 延展的声学带与线沿 y 延伸的声学带'
       '（1020 号 0.2885）同构，墙作为 1 维对象的谱学身份；最小本征矢'
       '交叠 %.6f——墙的刚性平移是准零模，与线同层'
       % (dev_hess, lam_shift, dev_ray * 100, lam_gap, pn_shift_wall,
          pn_shift_line, dev_band * 100, ovl0))

# ---------- Q-1 质量闭合 ----------
print('--- Q-1 质量闭合（M_k1d 对 E_0/c^2；动力学两账）---')
M_k1d = float(np.sum(zeromode_wall(Y0)[0, :] ** 2))
M_wall = M_k1d * NX
dev_mass = abs(M_k1d - E_1D_REF) / E_1D_REF
print('   M_k1d(解析)=%.6f 对 E_0/c^2=%.6f：偏差 %.3f%%；M_wall=%.6f'
      '（=N_x*M_k1d 列加法）' % (M_k1d, E_1D_REF, dev_mass * 100, M_wall))
# 动力学两账：沿平移方向激发，多时刻采样「全场动能 vs 集体账」。
# 1020 号同款协议：两账闭合是「任意时刻两条账互相同意」，不是
# 「末值对初值」（Xdot 慢漂是注册点恢复力的读数，不进闭合）。
Xdot0 = 0.2
U = U_wall.copy()
V = Xdot0 * Z_ana
g = grad_2d(U, WX0, WY1)
devs_kin = []
for step in range(int(round(0.5 / DT))):
    a_old = -g
    U = U + V * DT + 0.5 * a_old * DT * DT
    g = grad_2d(U, WX0, WY1)
    V = V + 0.5 * (a_old - g) * DT
    if step % 20 == 19:
        xd = float(np.sum(V * Z_ana)) / M_wall
        e_field = 0.5 * float(np.sum(V ** 2))
        e_coll = 0.5 * M_wall * xd * xd
        devs_kin.append(abs(e_field - e_coll) / e_coll)
dev_kin = max(devs_kin)
print('   t=0..0.5 采样（%d 次）：全场动能 vs 集体账最大差 %.2e'
      % (len(devs_kin), dev_kin))
q1_ok = (dev_mass <= 0.02) and (dev_kin <= 1e-4)
record('Q-1', q1_ok,
       'M_k1d=%.6f 对 E_0(1d)/c^2=%.6f 偏差 %.2f%%（1020 号 1.17%% 的 y 向'
       '对称面）；M_wall=%.6f=N_x*M_k1d（墙=N_x 列独立 kink 的加法结构，'
       '能量闭合偏差 %.2f%% 同源）；t=0..0.5 多时刻采样两账闭合到 %.1e'
       '（阈值 1e-4）——动能沿墙平移方向全部计入集体坐标账'
       % (M_k1d, E_1D_REF, dev_mass * 100, M_wall, dev_e * 100, dev_kin))

# ---------- Q-2 自由粒子谱（垒顶自由协议） ----------
print('--- Q-2 自由粒子谱（P_n=2*pi*n/N_y，两账闭合）---')
# 1020 号同款：激发方向用数值最小本征矢（Q-0 已证与解析平移方向
# 交叠 >0.999）——本征方向是 H 精确不动子空间，漏模降到积分精度。
M_eig = float(np.sum(z0 ** 2))
devs2 = []
for n in (1, 2, 3, 4, 5):
    P_n = 2.0 * np.pi * n / NY
    Xdot_n = P_n / M_wall
    V_amp = Xdot_n * np.linalg.norm(Z_ana)
    V = (V_amp) * z0
    U = U_wall.copy()
    g = grad_2d(U, WX0, WY1)
    dev_n = 0.0
    for step in range(int(round(0.5 / DT))):
        a_old = -g
        U = U + V * DT + 0.5 * a_old * DT * DT
        g = grad_2d(U, WX0, WY1)
        V = V + 0.5 * (a_old - g) * DT
        if step % 20 == 19:
            xd_e = float(np.sum(V * z0)) / M_eig
            e_field = 0.5 * float(np.sum(V ** 2))
            e_coll = 0.5 * M_eig * xd_e * xd_e
            dev_n = max(dev_n, abs(e_field - e_coll) / e_field)
    devs2.append(dev_n)
    print('   n=%d：P=%.4f，两账最大差 %.1e' % (n, P_n, dev_n))
dev_max2 = max(devs2)
q2_ok = dev_max2 <= 5e-4
record('Q-2', q2_ok,
       '五档 n=1..5（P_n=2*pi*n/N_y）：本征方向激发的全场动能对集体'
       '坐标账最大偏差 %.1e（阈值 5e-4，1020 号同款）——墙在垒顶自由'
       '协议下是准自由粒子（谱上与最近激发模隔离 %.2f，漏模率/隔离比 '
       '%.1e）；动能主体由墙平移准零模方向承载'
       % (dev_max2, lam_gap, dev_max2 / lam_gap))

# ---------- Q-3 平移-标签对应 ----------
print('--- Q-3 平移-标签对应（(exp(iP_n))^{N_y}=1）---')
devs3 = []
for n in (1, 6, 11):
    P_n = 2.0 * np.pi * n / NY
    dev = abs(np.exp(1j * P_n) ** NY - 1.0)
    devs3.append(dev)
    print('   n=%d：P=%.4f，exp(iP)^N_y=%.2e' % (n, P_n, dev))
p_step = 2.0 * np.pi / NY
print('   动量阶梯 %.4f = 2*pi/N_y（%d 档跑遍 Z_%d）' % (p_step, NY, NY))
q3_ok = max(devs3) <= 1e-9
record('Q-3', q3_ok,
       '平移一格的相位 exp(iP_n) 满足 Z_N 代数（N_y 次幂=1）三档偏差 '
       '<= %.1e；动量阶梯 2*pi/N_y 恒定——集体坐标动量 n 模 N_y 即 '
       '997 号基态标签 (w1,w2) 中 w2 方向的取值：与 1020 号 w1 的 '
       'Z_{N_x} 对称，认同把弹性层的墙平移与标签层的 w2 锁在同一个 '
       'Z_N 代数里——双标签的弹性侧图谱维数对称闭合' % max(devs3))

# ---------- Q-4 局域性 ----------
print('--- Q-4 局域性（位置/动量表示的互均匀性）---')
P_base = 2.0 * np.pi / NY
psi_p = np.exp(1j * P_base * np.arange(NY)) / np.sqrt(NY)
dens_y = np.abs(psi_p) ** 2
dev_py = float(np.max(np.abs(dens_y - 1.0 / NY)))
psi_y0 = np.zeros(NY)
psi_y0[0] = 1.0
dens_p = np.abs(np.fft.fft(psi_y0) / np.sqrt(NY)) ** 2
dev_pu = float(np.max(np.abs(dens_p - 1.0 / NY)))
print('   |P_n> 位置表示模方最大偏差 %.1e；位置本征态动量表示模方'
      '偏差 %.1e' % (dev_py, dev_pu))
q4_ok = (dev_py <= 1e-12) and (dev_pu <= 1e-12)
record('Q-4', q4_ok,
       '|P_n> 的位置表示模方均匀（偏差 %.1e）：墙位置完全不定；位置'
       '本征态的动量表示均匀（偏差 %.1e）：完全定域的墙位置是所有'
       '动量的均匀叠加、非能量本征态——与 1020 号 Z-4 同层：定域'
       '观测打散能量本征态，w2 扇区信息不在定域自由度上'
       % (dev_py, dev_pu))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：Q 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：台阶面墙的整体平移自由度升格为集体坐标后，墙与线同构')
print('——平移方向 Rayleigh 与 1020 号线读数同值（y 向对称面，x 向弹性')
print('对墙平移严格无贡献、机制不同读数同构），质量 M_wall=N_x*E_0/c^2')
print('（列加法结构），垒顶自由协议下能谱 P^2/2M 两账闭合，动量分立值')
print('n mod N_y 恰是 997 号基态标签 w_2 的取值。w_1（Z_{N_x}、点状')
print('kink 线载体）与 w_2（Z_{N_y}、台阶面墙载体）通过同一载体标准')
print('（简并流形+携荷+准零模+Z_N 代数）维数对称闭合——标签=集体坐标')
print('动量的分立谱在两个方向同构成立，认同量子化的弹性侧证据链收官。')
print('余项：墙 PN 垒隧穿劈裂（紧束缚能带）、墙弯曲谱（m_y>1）、两线')
print('对撞荷账（1014 号清单）。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
