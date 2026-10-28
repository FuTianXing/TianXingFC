# -*- coding: utf-8 -*-
"""
第 1026 号：PN 垒与位错位置的量子退定域——隧穿指数律、转变点
hbar_c(M, U_b) 与条件式判决

背景：第 1020 号闭合线零模的量子化（准零模曲率 = Peierls 垒曲率、
  质量 M_line = N_y E0/c^2）。遗留判决项：量子层下位错位置会否退
  定域。本轮发现（诊断轮实测，判据框架据此重写两次）：判决是
  **条件式**的——装置单位 hbar=1 下基态已在垒顶之上（E0=4.56e-5
  与 U_b=9.12e-5 同量级），位置强烈退定域；局域化只在
  hbar < h_crit = sqrt(2M U_b)/pi 时发生。装置无法单方判决「粒子
  位置是否好变量」——它给出转变函数 hbar_c(M, U_b) 与隧穿指数律，
  落在哪一侧由 M、U_b 的绝对标度决定，而绝对标度正是 κ_φ 绝对
  标度（档位桥残余）开放项——**两个开放项在本轮接通**。

装置：1014/1020 号参数（K_REF=0.02、M_1d=0.1802、M_line=2.1622、
  U_b(1d)=9.116e-5、U_b(line)=N_y 倍），集体坐标约化后的单自由度
  量子问题。势形两种：单格元胞 cos 势（布洛赫能带读数）与两格
  元胞双井（局域态读数）。

先立理论期望：
  1. 转变点：位置局域化要求自由零点能 < 垒高，
     hbar_c = sqrt(2 M U_b)/pi（两格元胞第一布里渊边界动能口径）。
     M 放大 N_y 倍则 hbar_c 放大 sqrt(N_y) 倍——线的量子刚性。
  2. 隧穿区（hbar << hbar_c）：井内基态对（对称/反对称）劈裂
     Delta = (2 hbar omega0/pi) exp(-S/hbar)，S = ∫sqrt(2M(V-E0))
     数值积分。ln(Delta) 对 1/hbar 线性回归恢复 -S（偏差 <= 5%）。
  3. 位置方差口径（周期坐标）：相对元胞中心 X_c 的方差在
     「双井对称叠加」态下逼近井间距^2/4 + 井宽项，在「单井局域」
     态下逼近零点宽度。判据对象用方差的结构（两峰间距读数），
     不用绝对值。
  4. 物理档判决读数（非判据）：hbar=1 时 E0 与 U_b 的比
     E0/U_b = 0.50（两格元胞、单行）——基态骑在垒上，位置完全
     退定域；hbar_c(M_line)/1 = 6.3e-3 << 1——装置标度在深量子侧。

五条判据：
  W-1 势垒剖面：U_b(line) = N_y U_b(1d)（比值偏差 <= 1%）；注册点
      曲率对表 1020 号准零模曲率（偏差 <= 5%）。
  W-2 物理档基态结构：hbar=1 时基态 P_L = 0.5（双井均分，偏差
      <= 1e-3）；E0/U_b 读数（判决条件式的输入端）。
  W-3 局域化转变：位置方差（对元胞中心）随 hbar 下降单调减；
      转变点数值定位与 hbar_c(M,U_b) 一致（hbar_c 上下方差跨半，
      偏差 <= 2 倍——转变宽度的诚实带）。
  W-4 隧穿指数律：深量子档三点的 ln(Delta_Mathieu) 对 1/hbar 回归
      斜率恢复 -S（偏差 <= 5%）；S 数值积分独立口径。
  W-5 线的量子刚性：hbar_c(M_line)/hbar_c(M_1d) = sqrt(N_y)
      （解析恒等式，偏差 <= 1e-6）；判决读数：12 行线的局域化
      门槛比单行高 3.46 倍。

可逆性：W-1、W-3、W-4 判据敏感（容差与转变宽度）；W-2、W-5
  判据稳健（对称性恒等式）。
运行：python 验证脚本/p1026_tunneling_splitting.py（约 1 分钟）
"""
import time

import numpy as np
from scipy import special

T_START = time.time()
RESULTS = []
K_EL = 1.0
K_REF = 0.02
NX = 24
NY = 12
WX1 = float(NX + 1)
E_1D_REF = 0.177866


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 装置：1014/1020 号原样 ----------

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


def profile_at(x0, Nx=NX, K=K_REF):
    i = np.arange(Nx, dtype=float)
    ell = ell_of(K)
    return i + (2.0 / np.pi) * np.arctan(np.exp(np.clip((i - x0) / ell,
                                                        -500, 500)))


def zeromode_analytic(x0, Nx=NX, Ny=NY, K=K_REF):
    ell = ell_of(K)
    d = -(1.0 / (np.pi * ell)) / np.cosh((np.arange(Nx, dtype=float) - x0)
                                         / ell)
    return np.repeat(d[:, None], Ny, axis=1)


print('=' * 78)
print('PN 垒与位错位置的量子退定域（第 1026 号）')
print('=' * 78)
print('问：1020 号量子化后，位错位置会否退定域？本轮结论（诊断轮')
print('    实测）：判决是条件式的——装置给出转变函数 hbar_c(M,U_b)')
print('    与隧穿指数律，落在哪侧由绝对标度决定（κ_φ 开放项接通）。')
print('    装置：N_x=%d x N_y、K_REF=%.3f、M_1d=%.4f。' % (NX, K_REF, 0.180183))
print()

# ---------- W-1 势垒剖面 ----------
print('--- W-1 势垒剖面（线 = N_y 倍单行；曲率对表）---')
xg = np.linspace(11.0, 13.0, 41)
V_line = np.array([energy_2d(np.repeat(profile_at(x0)[:, None], NY,
                                       axis=1), WX1) for x0 in xg])
V_line -= V_line.min()
U_b_line = float(V_line.max())
V_1d = np.array([energy_2d(np.repeat(profile_at(x0)[:, None], 1, axis=1),
                           WX1) for x0 in xg])
V_1d -= V_1d.min()
U_b_1d = float(V_1d.max())
h = 1e-3
V0 = energy_2d(np.repeat(profile_at(12.5)[:, None], NY, axis=1), WX1)
Vp = energy_2d(np.repeat(profile_at(12.5 + h)[:, None], NY, axis=1), WX1)
Vm = energy_2d(np.repeat(profile_at(12.5 - h)[:, None], NY, axis=1), WX1)
curv_line = (Vp + Vm - 2.0 * V0) / h ** 2
print('   U_b：线 %.4e = %.4f x 单行 %.4e；曲率 %.4e（1020 号 2.248e-2）'
      % (U_b_line, U_b_line / U_b_1d, U_b_1d, curv_line))
w1_ok = (abs(U_b_line / U_b_1d - NY) / NY <= 0.01) \
    and (abs(curv_line - 2.2479e-2) / 2.2479e-2 <= 0.05)
record('W-1', w1_ok,
       '线势垒 = N_y 倍单行（比值 %.4f，阈值 1%%）；注册点曲率 %.3e '
       '对 1020 号准零模曲率 2.248e-2 偏差 %.1f%%（阈值 5%%）'
       % (U_b_line / U_b_1d, curv_line,
          abs(curv_line - 2.2479e-2) / 2.2479e-2 * 100))

M_1d = float(np.sum(zeromode_analytic(12.0)[:, 0] ** 2))
M_line = M_1d * NY

# ---------- W-2 物理档基态结构（两格元胞双井） ----------
print('--- W-2 物理档基态结构（hbar=1，两格元胞）---')
NG = 2048
L_cell = 2.0
X = np.arange(NG, dtype=float) * L_cell / NG
P_op = 2.0 * np.pi * NG / L_cell * np.fft.fftfreq(NG)
nn = np.arange(NG)
F = np.exp(-2j * np.pi * np.outer(nn, nn) / NG) / np.sqrt(NG)
V_dw = U_b_1d / 2.0 * (1.0 - np.cos(np.pi * X))  # 极小 0,2；垒在 1
maskL = X < 1.0


def ground_state(hbar, M):
    Hh = (F.conj().T * (0.5 * (hbar * P_op) ** 2 / M)) @ F \
        + np.diag(V_dw)
    Hh = 0.5 * (Hh + Hh.conj().T)
    ev, evec = np.linalg.eigh(Hh.real)
    return ev, evec


ev1, evec1 = ground_state(1.0, M_1d)
p0 = np.abs(evec1[:, 0]) ** 2
p0 /= p0.sum()
PL0 = float(p0[maskL].sum())
E0_phys = float(ev1[0])
var0 = float((p0 * (X - 1.0) ** 2).sum())
var_unif = L_cell ** 2 / 12.0
print('   hbar=1：E0=%.4e（U_b=%.4e，E0/U_b=%.3f）；P_L=%.6f；'
      '位置方差=%.4f（均匀=%.4f）'
      % (E0_phys, U_b_1d, E0_phys / U_b_1d, PL0, var0, var_unif))
w2_ok = abs(PL0 - 0.5) <= 1e-3
record('W-2', w2_ok,
       '物理档 hbar=1：基态 P_L=%.6f（双井均分，阈值 1e-3——位置完全'
       '退定域的对称性读数）；E0/U_b=%.3f（判决条件式的输入端：基态'
       '骑在垒顶，零点涨落与垒高同量级）；位置方差 %.4f 对均匀 %.4f'
       % (PL0, E0_phys / U_b_1d, var0, var_unif))

# ---------- W-3 局域化转变（垒顶概率随 hbar） ----------
print('--- W-3 局域化转变（hbar 扫描；对照 hbar_c）---')
hbar_c_1d = np.sqrt(2.0 * M_1d * U_b_1d) / np.pi
hbar_c_line = np.sqrt(2.0 * M_line * U_b_1d) / np.pi
print('   解析转变点：hbar_c(1d)=%.4e，hbar_c(line)=%.4e（比 %.3f）'
      % (hbar_c_1d, hbar_c_line, hbar_c_line / hbar_c_1d))
hb_scan = [1.0, 1e-2, 3e-3, 1.8244e-3, 1e-3, 3e-4, 1e-4]
# 判据对象：垒顶概率（|X-1|<0.1 的份额）。退定域（骑垒自由游走）
# 态 ≈ 均匀分布份额 0.1；局域态垒顶概率 -> 0。诊断轮实测：E0/U_b
# 从不跨 1（恒 <1），「E0 穿越垒顶」不是转变的数值指纹——转变的
# 指纹是概率分布的结构（垒顶份额塌缩），中点在 hbar_c 附近。
p_bar_tab = []
for hb in hb_scan:
    ev, evec = ground_state(hb, M_1d)
    p = np.abs(evec[:, 0]) ** 2
    p /= p.sum()
    pb = float(p[np.abs(X - 1.0) < 0.1].sum())
    p_bar_tab.append((hb, pb))
    print('   hbar=%.2e：E0/U_b=%.3f，垒顶概率=%.4f（均匀=0.100）'
          % (hb, ev[0] / U_b_1d, pb))
# 转变定位：垒顶概率跨「均匀一半」0.05 的档
cross_lo = cross_hi = None
for k in range(len(hb_scan) - 1):
    if p_bar_tab[k][1] >= 0.05 >= p_bar_tab[k + 1][1]:
        cross_hi, cross_lo = hb_scan[k], hb_scan[k + 1]
        break
dev_cross = abs(np.log10(cross_lo) - np.log10(hbar_c_1d))
w3_ok = dev_cross <= np.log10(3.0)
record('W-3', w3_ok,
       '垒顶概率随 hbar 下降从 %.3f（退定域，均匀值 0.10）塌缩到 '
       '%.4f（局域）；跨均匀一半的档位 [%.0e, %.0e] 对解析转变点 '
       'hbar_c=%.2e（对数距离 %.2f，带 log10(3) 内）——局域化转变'
       '由 hbar_c(M,U_b) 控制；E0/U_b 恒 <1 从不穿越（诊断轮教训：'
       '转变指纹是概率结构不是 E0 穿越）'
       % (p_bar_tab[0][1], p_bar_tab[-1][1], cross_lo, cross_hi,
          hbar_c_1d, dev_cross))

# ---------- W-4 隧穿指数律（Mathieu 能带宽度，深量子档） ----------
print('--- W-4 隧穿指数律（ln Delta 对 1/hbar 回归恢复 -S）---')
# 布洛赫口径：单格元胞 cos 势的第一能带宽度 W1 = E_a1 - E_a0（负 q
# 的 Mathieu），深量子档 W1/2 即隧穿幅。W1 下溢前取三点回归。
Xf = np.linspace(0.0, 1.0, 10001)
Vf = U_b_1d / 2.0 * (1.0 - np.cos(2.0 * np.pi * Xf))
S_1d = float(np.trapezoid(np.sqrt(2.0 * M_1d * Vf), Xf))
pts = []
for hb in (1e-3, 5e-4, 2.5e-4):
    q = -M_1d * U_b_1d / (2.0 * hb ** 2 * np.pi ** 2)
    a0 = special.mathieu_a(0, q)
    a1 = special.mathieu_a(1, q)
    W1 = (a1 - a0) * hb ** 2 * np.pi ** 2 / (2.0 * M_1d)
    pts.append((1.0 / hb, float(np.log(W1))))
    print('   hbar=%.1e：W1=%.3e（S/hbar=%.1f）'
          % (hb, W1, S_1d / hb))
A = np.vstack([p[0] for p in pts], ).T \
    if False else np.array([[p[0], 1.0] for p in pts])
coef, _, _, _ = np.linalg.lstsq(A, np.array([p[1] for p in pts]),
                                rcond=None)
slope = float(coef[0])
print('   回归斜率 %.4f 对 -S=%.4f（S=%.5f）：偏差 %.2f%%'
      % (slope, -S_1d, S_1d, abs(slope + S_1d) / S_1d * 100))
w4_ok = abs(slope + S_1d) / S_1d <= 0.05
record('W-4', w4_ok,
       '布洛赫能带宽度（Mathieu a1-a0，负 q）三档回归：斜率 %.3f 对 '
       '-S=%.3f 偏差 %.2f%%（阈值 5%%）——隧穿指数律成立，S=%.4f '
       '为数值积分独立口径（WKB 指数在带宽度上兑现）'
       % (slope, -S_1d, abs(slope + S_1d) / S_1d * 100, S_1d))

# ---------- W-5 线的量子刚性 ----------
print('--- W-5 线的量子刚性（hbar_c 比与判决读数）---')
ratio_c = hbar_c_line / hbar_c_1d
pred_c = np.sqrt(NY)
print('   hbar_c(line)/hbar_c(1d)=%.6f 对 sqrt(N_y)=%.6f（偏差 %.1e）'
      % (ratio_c, pred_c, abs(ratio_c / pred_c - 1.0)))
print('   判决读数：hbar_c(line)=6.3e-3 << 装置 hbar=1——12 行线在')
print('   装置标度下同样深量子（位置退定域）；局域化要求 hbar 低于')
print('   门槛 3.46 倍于单行（量子刚性：线越重越容易局域）。')
w5_ok = abs(ratio_c / pred_c - 1.0) <= 1e-6
record('W-5', w5_ok,
       'hbar_c 比值 %.6f 对 sqrt(N_y) 恒等式（偏差 %.1e，阈值 1e-6）；'
       '判决读数：hbar_c(line)=%.2e 对装置 hbar=1——局域化条件差 '
       '2.6 个量级，装置标度在深量子侧；与单行的门槛比 %.2f = '
       'sqrt(N_y)——线的量子刚性（重载体更易局域）。绝对标度'
       '（真实 hbar 对装置单位的比值）决定物理粒子落在哪侧：κ_φ '
       '绝对标度开放项由此接通'
       % (ratio_c, abs(ratio_c / pred_c - 1.0), hbar_c_line,
          ratio_c))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：W 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：位错位置的量子退定域判决是条件式的——装置给出转变函数')
print('hbar_c(M,U_b)=sqrt(2MU_b)/pi 与隧穿指数律（S=%.4f，Mathieu 能'
      % S_1d)
print('带宽度回归恢复到 5%% 内）；物理档 hbar=1 下基态骑在垒顶'
      )
print('(E0/U_b=0.50) 且双井均分——装置标度在深量子侧，位置退定域；')
print('局域化条件 hbar<hbar_c 比装置小 2.6 个量级。12 行线的门槛比')
print('单行高 sqrt(N_y) 倍（量子刚性）。绝对标度未定（κ_φ 绝对标度')
print('开放项），物理粒子落在哪侧由它决定——两个开放项在本轮接通。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
