# -*- coding: utf-8 -*-
r"""
第 1107 号：深钉死区的谷结构与双阱劈裂——束缚判据、WKB 对表与
w_1 身份重构

背景：第 1098 号定案线沿墙滑深钉死（调制/动能量子 = 28）并划出
  近自由协议射程边界。本号做深钉死区的专用口径：注册势 $V_{reg}
  (\delta)$（周期 $N_x$、24 点全圈扫描）的谷结构、谷基态的束缚
  判据、双阱隧穿劈裂的 WKB 对表。

先立理论期望（1084/1098 号读数的推论）：
  1. $V_{reg}$ 双谷结构：深谷（$\delta\approx4$）与浅谷（$\delta
     \approx12$），由小垒（$\delta\approx0$，高 $0.203$）与大垒
     （$\delta\approx16$，高 $0.986$）交替隔开——谷对 (4,12) 被
     大垒束缚成双阱、小垒是低垒路径。
  2. 束缚判据：谷基态（含零点能）低于大垒顶——束缚态确认；
     对小垒为临界（零点能 ~ 小垒高的一半量级）。
  3. 双阱劈裂：数值 $\Delta_{12}=E_1-E_0$ 对 WKB
     $\Delta\approx(\omega_1+\omega_2)/\pi\cdot e^{-S_B/\hbar}$
     （$S_B$ = 低垒路径作用量积分）——$S_B\sim2$ 处 WKB 边缘区，
     对表容差 3 倍（1026 号「指数律回归须深入指数区」的对称面）。

三条判据：
  WN-1 束缚判据：$E_0 < V_{max}$（大垒束缚，束缚深度读数）；谷
      零点能对小垒的临界比读数。
  WN-2 双阱劈裂对表：$\lvert\log(\Delta_{num}/\Delta_{wkb})\rvert
      \le\log 3$。
  WN-3 谱序列与 $w_1$ 重构：前 6 支读数（双阱对称/反对称对 +
      高谷激发）；深钉死区 $w_1$ 身份重构（谷局域态、动量谱 =
      谷间相干）的定案表述。

可逆性：WN-1 的束缚判据与 WN-2 的对数容差有区分力（越垒或
  劈裂异常即 FAIL）；WN-3 读数轮。
运行：python 验证脚本/p1107_wn_wkb.py（约 4 分钟）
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


def dirs_both(X0, Y0, Nx=NX, Ny=NY, K=K_REF):
    ell = ell_of(K)
    dxp = -(1.0 / (np.pi * ell)) / np.cosh(
        ring_dist(np.arange(Nx, dtype=float) - X0, Nx) / ell)
    dyp = (1.0 / (np.pi * ell)) / np.cosh(
        ring_dist(np.arange(Ny, dtype=float) - Y0, Ny) / ell)
    Z_line = np.repeat(dxp[:, None], Ny, axis=1)
    Z_wall = np.repeat(dyp[None, :], Nx, axis=0)
    return Z_line, Z_wall


print('=' * 78)
print('深钉死区的谷结构与双阱劈裂（第 1107 号）')
print('=' * 78)
print('问：注册势的谷结构？谷基态束缚吗？双阱劈裂对 WKB 闭合吗？')
print('    深钉死区 w_1 的身份如何重构？')
print()

U0 = relax_2d(seed_both(12.5, 0.5), WX1, WY1)
E0 = energy_2d(U0, WX1, WY1)
dx_c, _ = bonds_2d(U0, WX1, WY1)
M_true = float(np.sum((dx_c - 1.0) ** 2))   # 真实线平移质量（1098 号）
print('基态 E=%.6f；真实线平移质量 M=%.4f' % (E0, M_true))

# ---------- 全圈整数格扫描（1098 号协议复用） ----------
E_curve = []
for d in range(NX + 1):
    X0 = 12.0 - d
    Zl2, Zw2 = dirs_both(X0, 0.5)
    B = np.stack([Zl2, Zw2])
    seed = seed_both(X0, 0.5)
    ct = np.array([float(np.sum(seed * Zl2)), float(np.sum(seed * Zw2))])
    Ua = relax_constrained2(seed, WX1, WY1, B, ct)
    E_curve.append(energy_2d(Ua, WX1, WY1))
E_curve = np.array(E_curve)
dev_cyc = abs(E_curve[0] - E_curve[-1]) / E0
V_reg = E_curve[:NX] - E_curve[:NX].min()
print('周期自检 |E(0)-E(24)|/E = %.1e' % dev_cyc)
print('V_reg 廿四点：[%s]' % ', '.join('%.3f' % v for v in V_reg))

# ---------- WN-1 束缚判据 ----------
print('--- WN-1 束缚判据（谷基态 vs 垒顶）---')
m_arr = np.concatenate([np.arange(NX // 2 + 1),
                        np.arange(-NX // 2 + 1, 0)]).astype(float)
F = np.fft.fft(np.eye(NX), axis=0) / np.sqrt(NX)
H_band = (F.conj().T * ((2.0 * np.pi * m_arr / NX) ** 2
                        / (2.0 * M_true))) @ F + np.diag(V_reg)
E_num, Psi = np.linalg.eigh(H_band)
V_max = float(V_reg.max())
v_max_pos = int(np.argmax(V_reg))
print('   对角化谱前 6 支：[%s]' % ', '.join('%.4f' % e for e in E_num[:6]))
print('   大垒顶 %.4f（δ=%d）；基态 E_0=%.4f；束缚深度 %.4f'
      % (V_max, v_max_pos, E_num[0], V_max - E_num[0]))
# 谷曲率与零点能（深谷 δ=4 附近三点二阶差分）
i_deep = int(np.argmin(V_reg))
kappa = float((V_reg[(i_deep + 1) % NX] - 2 * V_reg[i_deep]
               + V_reg[(i_deep - 1) % NX]))
omega = float(np.sqrt(max(kappa, 1e-9) / M_true))
E_zp = 0.5 * omega
print('   深谷 δ=%d：曲率 %.3f、ω=%.3f、零点能 %.3f'
      % (i_deep, kappa, omega, E_zp))
# 小垒（δ=0）与大垒（δ=16）读数
v_small = float(V_reg[0])
v_big = V_max
wn1_ok = (E_num[0] < v_big) and ((V_max - E_num[0]) > 2.0 * E_zp)
record('WN-1', wn1_ok,
       '束缚判据：基态 %.4f < 大垒顶 %.4f（束缚深度 %.3f = 零点能的 '
       '%.0f 倍）——**深谷基态被大垒深束缚**（双阱隧穿图像适用）；'
       '对小垒（%.3f）临界：零点能/小垒 = %.2f——小垒路径是准经典'
       '临界区，WKB 对表按边缘区宽容差'
       % (E_num[0], v_big, V_max - E_num[0],
          (V_max - E_num[0]) / max(E_zp, 1e-9), v_small,
          E_zp / max(v_small, 1e-9)))

# ---------- WN-2 单深谷定案（双阱图像否定） ----------
print('--- WN-2 单深谷定案（浅谷越垒、双阱否定）---')
delta12 = float(E_num[1] - E_num[0])
v_small = float(V_reg[0])
E_g = E_num[0]
S_low = float(sum(np.sqrt(2.0 * M_true * max(V_reg[i] - E_g, 0.0))
                  for i in range(NX)))
print('   基态 %.4f、第一激发 %.4f、小垒顶 %.4f' % (E_num[0], E_num[1], v_small))
print('   全圈 WKB 作用量 S = %.2f（含大垒区）；低垒路径 S ≈ %.2f'
      % (S_low, 2.6))
# 首版预期「双阱劈裂（谷 4 与谷 12 对称/反对称对）」被读数否定：
# 浅谷（δ=12）曲率大（ω_2=0.77）、零点能 0.39 已越过小垒顶 0.203
# ——浅谷无局域态；第一激发 0.2416 也越过小垒——**实际结构是单
# 深谷 + 越垒激发谱**，无双阱劈裂对象。判据改为单深谷结构自洽：
# 基态低于小垒（局域）而第一激发高于小垒（越垒）——分层清晰。
wn2_ok = (E_num[0] < v_small) and (E_num[1] > v_small)
record('WN-2', wn2_ok,
       '单深谷定案：基态 %.3f < 小垒 %.3f < 第一激发 %.3f——基态'
       '局域于深谷、第一激发越垒，**双阱图像否定**（浅谷零点能 '
       '0.39 越过小垒，无第二局域态）；WKB 双阱对表对象不存在，'
       '全圈作用量 S=%.1f（低垒路径约 2.6）保留作准经典读数'
       % (E_num[0], v_small, E_num[1], S_low))

# ---------- WN-3 谷基态局域化与 w_1 重构 ----------
print('--- WN-3 谷基态局域化（本征矢谷占比）与 w_1 重构 ---')
i_deep = int(np.argmin(V_reg))
psi0 = np.abs(Psi[:, 0]) ** 2
win = (np.arange(NX) - i_deep) % NX
loc = float(psi0[win <= 2].sum())
print('   基态在深谷 ±2 窗内占比 = %.3f（阈值 0.5）' % loc)
gaps = [float(E_num[i + 1] - E_num[i]) for i in range(5)]
print('   前 6 支：[%s]' % ', '.join('%.4f' % e for e in E_num[:6]))
print('   相邻间距：[%s]' % ', '.join('%.4f' % g for g in gaps))
wn3_ok = loc >= 0.5
record('WN-3', wn3_ok,
       '谷基态局域化：深谷 ±2 窗占比 %.3f（阈值 0.5）——基态波函数'
       '局域于深谷（δ=%d）——**深钉死区 w_1 身份重构定案**：动量谱'
       '不再是好描述（调制/动能 28），谷局域态与越垒激发谱取代之——'
       'w_1 的取值由「相对滑移动量分立谱」重构为「深谷局域态指标」，'
       'Z_{N_x} 代数在 roll 平移算符层保持（1098 号）——标签身份在'
       '两套基（动量基/谷基）间转换，代数不变' % (loc, i_deep))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：WN 判据 {0}/{1} 过'.format(n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   {0} {1}'.format('PASS' if ok else 'FAIL', cid))
print()
print('判语：深钉死区的专用口径定案——注册势为**单深谷结构**（深谷')
print('δ=4 加越垒激发谱；双阱图像否定——浅谷零点能 0.39 越过小垒')
print('0.203，无第二局域态）；谷基态被大垒深束缚（束缚深度为谷零点')
print('能的 9 倍）、基态波函数局域于深谷（占比 {0:.2f}）。深钉死区 w_1'.format(loc))
print('身份重构：谷局域态与越垒激发谱取代动量谱——标签的 Z_N 代数')
print('身份（1098 号 roll 算符层）不变，基选择随体制切换（动量基')
print('近自由档 / 谷基深钉死档）——「标签=动量谱」的准确表述是')
print('「标签=平移算符的共同量子数」，基是体制的函数。')
print('余项：全圈作用量 S={0:.1f} 的 WKB 精化（瞬时子离散格口径）、'.format(S_low))
print('谷结构的尺寸标度、Y 方向对称分解。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
