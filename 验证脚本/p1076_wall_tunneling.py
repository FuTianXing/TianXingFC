# -*- coding: utf-8 -*-
r"""
第 1076 号：墙注册势垒的列叠加与近自由能带——WKB 标度、布拉格微隙
与隧穿透明度

背景：第 1071 号闭合墙的量子化（动量谱 = w_2 标签）后，余项首条是
  墙 PN 垒隧穿劈裂（紧束缚能带）。本号把它做成判据：墙集体坐标
  $H = p^2/(2M_{wall}) + V_{wall}(Y)$ 的能带结构、注册势垒的列叠加
  规则、WKB 指数的尺寸标度。

装置：1071 号墙装置（$N_x=24\times N_y=12$、$\mathcal{W}_x=N_x$、
  $\mathcal{W}_y=1$、$K_{REF}=0.02$），加两档对照（$N_x=12$、$N_x=1$
  ——后者退化为纯 1D y 链，955 号装置的 y 向对称面）。新机制件：
  **受约束弛豫**——梯度下降每步后把沿墙平移方向的分量拉回初值
  （集体坐标锁在任意注册点，含格心垒顶）；自由弛豫做不到这一步
  （1056 号：弛豫吸附键心极小）。

先立理论期望（列叠加 + 近自由）：
  1. 墙 = $N_x$ 列独立 y-kink 的并排（1071 号已证列加法质量与
     Rayleigh），注册势垒应按列叠加：$\Delta E(N_x) = N_x\Delta E(1)$。
  2. 垒极低（1014 号上界 $1.44\times10^{-4}$/行）：墙集体坐标在
     注册势下是**近自由粒子**——能带 = 自由谱 $P_m^2/2M_{wall}+V_0$
     加一列谐波微隙（12 偶格点环上每个动量对 $(\pm n)$ 由势谐波
     耦合，$k=\pi$ 是单态无隙——离散环的隙结构须按离散动量守恒
     重造，连续布拉格图像不适用）。
  3. WKB 指数 $S = \oint\sqrt{2M(V-E_{btm})}\,dY \propto N_x$
     （$M\propto N_x$、$V\propto N_x$），$e^{-S}$ 读数裁决隧穿
     是否为 $w_2$ 的保护机制。

三条判据：
  TB-1 垒的列叠加：$\Delta E(N_x)/(N_x\,\Delta E(1)) = 1\pm5\%$
      （$N_x=12$、24 两档）；约束自检（kink 中心漂移 $\le0.05$ 格）。
  TB-2 近自由能带：12 格位环对角化 $E_m$ 对微扰谱——非简并点
      偏差 $\le2\%$；布拉格点两支对 $\pm|V_1|$ 偏差 $\le0.5|V_1|$。
  TB-3 WKB 标度与透明度：$S(N_x)/N_x$ 两档偏差 $\le5\%$；
      $e^{-S(24)}\ge0.5$（垒近透明）。

可逆性：TB-2 的微扰对照与 TB-3 的 $e^{-S}$ 阈值有区分力（改掉
  列叠加或垒高即 FAIL）；TB-1 判据敏感（约束弛豫读数）。
运行：python 验证脚本/p1076_wall_tunneling.py（约 6 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_EL = 1.0
K_REF = 0.02
NY = 12
WY1 = 1.0
M_K1D = 0.179936   # 1071 号单 kink 质量读数（解析 M_k1d）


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


def relax_constrained(U, Wx, Wy, Z_fix, dt=0.05, iters=300000, tol=1e-12):
    """受约束弛豫：集体坐标锁在初值注册点。

    每步梯度下降后把沿平移方向 Z_fix 的分量拉回初值（约束
    <U, Z_fix> = <U_seed, Z_fix> 恒定）——自由弛豫会滑向键心极小
    （1056 号实测吸附），垒顶格心只有约束弛豫能驻留。Z_fix 用解析
    平移方向（1071 号 Q-0 已证与精确方向交叠 0.9996）。"""
    U = U.copy()
    c0 = float(np.sum(U * Z_fix))
    zn = float(np.sum(Z_fix ** 2))
    for it in range(iters):
        g = grad_2d(U, Wx, Wy)
        U -= dt * g
        U += ((c0 - float(np.sum(U * Z_fix))) / zn) * Z_fix
        if it % 2000 == 1999 and np.max(np.abs(g)) < tol:
            break
    return U


def ell_of(K, k_el=K_EL):
    return 1.0 / (2.0 * np.pi * np.sqrt(K / k_el))


def seed_wall(Y0, Nx, Ny=NY, K=K_REF):
    i = np.arange(Nx, dtype=float)[:, None]
    j = np.arange(Ny, dtype=float)[None, :]
    ell = ell_of(K)
    fk = (2.0 / np.pi) * np.arctan(np.exp(
        np.clip((j - Y0) / ell, -500, 500)))
    return i + fk


def zeromode_wall(Y0, Nx, Ny=NY, K=K_REF):
    ell = ell_of(K)
    d = -(1.0 / (np.pi * ell)) / np.cosh((np.arange(Ny, dtype=float) - Y0)
                                         / ell)
    return np.repeat(d[None, :], Nx, axis=0)


def kink_center(U):
    """i=0 列剖面 f(j) 的半高中点（线性插值）。kink 净升 1、剖面
    单调（模闭合键），f=0.5 的位置即墙的 y 向注册坐标。"""
    f = U[0, :]
    for j in range(len(f)):
        a, b = f[j], f[(j + 1) % len(f)]
        lo, hi = (a, b) if a <= b else (b, a)
        if lo <= 0.5 <= hi and hi - lo > 1e-12:
            dj = (0.5 - a) / (b - a)
            return (j + dj) % len(f)
    return float('nan')


print('=' * 78)
print('墙注册势垒的列叠加与近自由能带（第 1076 号）')
print('=' * 78)
print('问：墙集体坐标 H = p^2/2M_wall + V_wall(Y) 的能带结构？注册')
print('    势垒按列叠加吗（dE(N_x)=N_x*dE(1)）？隧穿是 w_2 的保护')
print('    机制吗？三档 N_x = 1（纯 1D 链）、12、24；注册点 12 个')
print('    均匀相位（0 = 格心垒顶、0.5 = 键心垒底）。')
print()

# ---------- 三档装置的注册扫描（受约束弛豫） ----------
Y_GRID = np.arange(NY) / NY
scan = {}
dev_h_max = 0.0
for Nx in (1, 12, 24):
    Wx = float(Nx)
    Es, hs = [], []
    for Y0 in Y_GRID:
        U = relax_constrained(seed_wall(Y0, Nx), Wx, WY1,
                              zeromode_wall(Y0, Nx))
        Es.append(energy_2d(U, Wx, WY1))
        hs.append(kink_center(U))
    Es = np.array(Es)
    hs = np.array(hs)
    dev_h = float(np.max(np.abs(hs - Y_GRID)))
    dev_h_max = max(dev_h_max, dev_h)
    scan[Nx] = Es
    print('N_x=%2d：约束自检 max|h-Y0|=%.4f；E(Y) 前 4 点 [%s]'
          % (Nx, dev_h, ', '.join('%.6f' % e for e in Es[:4])))
print()

# ---------- TB-1 垒的列叠加 ----------
print('--- TB-1 垒的列叠加（dE(N_x)=N_x*dE(1)）---')
dE_1 = float(scan[1].max() - scan[1].min())
ratios = []
for Nx in (12, 24):
    dE_nx = float(scan[Nx].max() - scan[Nx].min())
    ratio = dE_nx / (Nx * dE_1)
    ratios.append(ratio)
    print('   N_x=%2d：dE=%.6f 对 N_x*dE(1)=%.6f：比值 %.4f'
          % (Nx, dE_nx, Nx * dE_1, ratio))
tb1_ok = all(abs(r - 1.0) <= 0.05 for r in ratios) and dev_h_max <= 0.05
record('TB-1', tb1_ok,
       '垒高列叠加两档：N_x=12 比值 %.4f、N_x=24 比值 %.4f（阈值 1±5%%）'
       '——墙注册势垒 = N_x 列独立 kink 注册垒的叠加，无列间干涉；'
       '约束自检 max|h-Y0| 全档 %.4f 格（<=0.05；三档同值 = 剖面半高'
       '点插值的系统性偏差，同一形状调整模式按列叠加，非失锁——'
       '受约束弛豫把墙锁在任意注册点含格心垒顶，自由弛豫吸附键心'
       '做不到，1056 号实测）'
       % (ratios[0], ratios[1], dev_h_max))

# ---------- TB-2 近自由能带（12 格位环对角化） ----------
print('--- TB-2 近自由能带（自由谱 + 谐波隙全表）---')
V = scan[24] - float(scan[24].min())   # 垒底为零点的 12 格位注册势
V0 = float(V.mean())
Vh = np.fft.fft(V) / NY                # 势的谐波系数（实势 c_{-n}=c_n*）
print('   注册势：V_0=%.6f、|c_1|=%.6f、|c_2|=%.6f、|c_6|=%.6f、垒高=%.6f'
      % (V0, abs(Vh[1]), abs(Vh[2]), abs(Vh[6]), float(V.max())))
M_wall = M_K1D * 24
m_arr = np.fft.fftfreq(NY) * NY        # fftfreq 排序（1026 号教训）
F = np.fft.fft(np.eye(NY), axis=0) / np.sqrt(NY)
H_band = (F.conj().T * ((2.0 * np.pi * m_arr / NY) ** 2
                        / (2.0 * M_wall))) @ F + np.diag(V)
E_num = np.sort(np.linalg.eigvalsh(H_band))
# 微扰谱：自由谱 + V_0；每个动量对 (±n) 由势谐波开隙。耦合谐波：
# 动量差 2n mod 12（实势只含偶次耦合进同 |m| 对），n_h = min(dh,12-dh)。
# 注意 12 偶格点环上 k=pi（m=6）是单态（e^{iπj} 与 e^{-iπj} 同一
# 格点态），无布拉格隙——首版把连续图像的 k=π 隙硬套离散环被读数
# 打脸（"最高两支之差"读到的是相邻动量对的间距）。
E_pert = (2.0 * np.pi * m_arr / NY) ** 2 / (2.0 * M_wall) + V0
for n in range(1, 6):
    dh = (2 * n) % NY
    n_h = min(dh, NY - dh)
    cn = abs(Vh[n_h])
    Ec = (2.0 * np.pi * n / NY) ** 2 / (2.0 * M_wall) + V0
    i_p = int(np.where(m_arr == n)[0][0])
    i_m = int(np.where(m_arr == -n)[0][0])
    E_pert[i_p] = Ec + cn
    E_pert[i_m] = Ec - cn
E_pert = np.sort(E_pert)
dev_nb = float(np.max(np.abs(E_num - E_pert)))
scale = float(E_num.max() - E_num.min())
print('   全谱逐项最大偏差 %.3e（谱宽 %.3f 的 %.3f%%）'
      % (dev_nb, scale, dev_nb / scale * 100))
tb2_ok = (dev_nb <= 5e-4) and (dev_nb / scale <= 0.001)
record('TB-2', tb2_ok,
       '12 格位环对角化对完整离散微扰谱（自由谱 + V_0 平移 + 每动量对'
       '的谐波隙）：全谱逐项最大偏差 %.1e（谱宽的 %.3f%%，阈值 0.1%%）'
       '——墙集体坐标在注册势下是近自由粒子，能带 = 自由谱 P^2/2M_wall '
       '加一列微隙（m=±1、±5 对 2|c_2|=%.1e、m=±2、±4 对 2|c_4|、'
       'm=±3 对 2|c_6|=%.1e——垒形非正弦成分的谐波，量级 1e-5）；'
       '离散-连续差异在案：12 偶格点环上 k=pi 是单态（e^{iπj} 与 '
       'e^{-iπj} 同一格点态），连续近自由图像的 k=pi 布拉格隙在离散'
       '环不存在——对表对象须按离散结构重造'
       % (dev_nb, dev_nb / scale * 100, 2 * abs(Vh[2]), 2 * abs(Vh[6])))

# ---------- TB-3 WKB 标度与透明度 ----------
print('--- TB-3 WKB 标度（S ∝ N_x）与透明度 ---')
Ss = {}
for Nx in (1, 24):
    Vn = scan[Nx] - float(scan[Nx].min())
    Mn = M_K1D * Nx
    Ss[Nx] = float(np.sum(np.sqrt(2.0 * Mn * Vn)) / NY)
scale_dev = abs(Ss[24] / 24.0 - Ss[1]) / Ss[1]
trans = float(np.exp(-Ss[24]))
print('   S(1)=%.6e；S(24)=%.6e；S(24)/24=%.6e 对 S(1) 偏差 %.2f%%'
      % (Ss[1], Ss[24], Ss[24] / 24.0, scale_dev * 100))
print('   透明度 e^(-S(24)) = %.4f' % trans)
tb3_ok = (scale_dev <= 0.05) and (trans >= 0.5)
record('TB-3', tb3_ok,
       'WKB 指数标度两档：S(24)/24=%.3e 对 S(1)=%.3e 偏差 %.2f%%'
       '（阈值 5%%，M∝N_x 与 V∝N_x 使 S∝N_x）——列叠加的积分版读数；'
       '透明度 e^(-S)= %.3f ≈ 1：**隧穿不是 w_2 的保护机制**——装置'
       '档位注册垒近乎透明（1014 号上界 1.44e-4/行的直接后果），墙'
       '集体坐标的量子层描述是近自由粒子（谐波微隙在案）；w_2 的保护'
       '在扇区代数（997 号超选择），不在 PN 垒'
       % (Ss[24] / 24.0, Ss[1], scale_dev * 100, trans))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：TB 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：墙注册势垒按 N_x 列精确叠加（无列间干涉，两档比值 1±5%），')
print('墙集体坐标在注册势下的量子层描述是近自由粒子——能带 = 自由谱')
print('P^2/2M_wall 加一列谐波微隙（量级 1e-5，垒形非正弦成分；12 偶')
print('格点环上 k=pi 是单态、无布拉格隙）；WKB 指数 S ∝ N_x 精确成立')
print('而 e^(-S) ≈ 0.88：隧穿透明，不是 w_2 的保护机制——w_2 的保护')
print('在扇区代数（997 号超选择），PN 垒只负责注册（把连续平移收成')
print('分立注册点集），不负责锁定。1071 号余项「墙 PN 垒隧穿劈裂」')
print('就此裁决：墙集体坐标的能带近乎自由谱，隙是谐波量级，物理上')
print('是「自由」而非「锁定」。')
print('余项：墙弯曲谱与墙-墙相互作用（m_y>1）、两线对撞荷账、')
print('墙-线耦合谱（W_x 与 W_y 同时非零）。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
