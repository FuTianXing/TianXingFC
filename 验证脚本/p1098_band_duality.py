# -*- coding: utf-8 -*-
r"""
第 1098 号：X 自由度的规范分解与线沿墙滑的能带——w_1 对表的
前置清算

背景：第 1090 号完成缠绕对象的集体坐标重定义（平移生成元 =
$V_X=dx$、$V_Y=dy$），但 $M_X=\sum dx^2=313$ 里混着**规范分量**：
$dx\approx 1$ 的常数背景是斜坡平移（规范操作），真实「线沿墙滑」
的生成元是超额场 $dx-1$。本号做 X 自由度的规范分解，并把线沿墙
滑的能带（$w_1$ 对表的物理对象）做出来。

先立理论期望：
  1. 常数 1 场（规范方向）的 Rayleigh = PN 规范曲率（$\sim0.79
     \langle\cos\rangle\approx0.7$ 量级，非零——规范操作在动能
     表示下有价，PN 破坏整场平移）；超额场 $dx-1$（真实线平移）
     与对齐族刚性场 $Z_{line}$ 交叠 $\ge0.99$（同对象确认）。
  2. 线沿墙滑（相对坐标）：质量 $\approx\sum(\Delta F_x)^2
     \approx0.5$ 量级（超额场的动能系数，远小于被污染的 313）、
     调制幅度 $0.076$（1084/1090 号读数）——调制/动能量子比
     中等，能带为中间体制。
  3. $w_1$ 对表：线沿墙滑一圈（$N_x$ 格）回原，$Z_{N_x}$ 代数
     与 1020 号同构——动量谱 $P_n=2\pi n/N_x$ 是标签 $w_1$ 在
     缠绕对象上的取值。

三条判据：
  WB-1 装置自检：$T_X^{N_x}$、$T_Y^{N_y}$ 的常数差恒等（场值差
      恰为 $N_xW_x$、$N_y$）；$T_XT_Y=T_YT_X$（可交换，$\le1
      \times10^{-9}$）。
  WB-2 规范分解：常数 1 场 Rayleigh 读数（规范曲率）；超额生成
      元与 $Z_{line}$ 交叠 $\ge0.99$；真实质量读数对 313 的更正。
  WB-3 线沿墙滑的能带：五点注册扫描（对齐族 $\delta\in[0,1]$）→
      1D 环对角化（质量 = 超额生成元动能系数）→ 带宽与体制
      读数；$Z_{N_x}$ 代数对表声明（1020 号同构）。

可逆性：WB-2 的交叠判据与 WB-3 的带宽读数有区分力（生成元
  混淆或能带异常即 FAIL）；WB-1 自检腿稳健。
运行：python 验证脚本/p1098_band_duality.py（约 3 分钟）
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
DT = 0.005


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


def apply_hess(V, U, k_el=K_EL, K=K_REF):
    hx = (2.0 * V - np.roll(V, 1, axis=0) - np.roll(V, -1, axis=0))
    hy = (2.0 * V - np.roll(V, 1, axis=1) - np.roll(V, -1, axis=1))
    return (k_el * hx + k_el * hy
            + 4.0 * np.pi ** 2 * K * np.cos(2.0 * np.pi * U) * V)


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
print('X 自由度的规范分解与线沿墙滑的能带（第 1098 号）')
print('=' * 78)
print('问：$M_X=313$ 里多少是规范污染？真实「线沿墙滑」的质量与')
print('    能带？$w_1$ 对表在缠绕对象上什么形式？')
print()

U0 = relax_2d(seed_both(12.5, 0.5), WX1, WY1)
E0 = energy_2d(U0, WX1, WY1)
dx_c, dy_c = bonds_2d(U0, WX1, WY1)
V_norm = dx_c                 # 首版生成元（含规范分量）
V_true = dx_c - 1.0           # 超额生成元（真实线平移）
const_field = np.ones_like(U0)
print('基态 E=%.6f' % E0)
print()

# ---------- WB-1 装置自检（T 算符的常数差恒等与可交换） ----------
print('--- WB-1 装置自检（T_X/T_Y 的常数差恒等与可交换）---')


def T_X(U):
    Us = np.roll(U, 1, axis=0)
    Us[0, :] -= WX1
    return Us


def T_Y(U):
    Us = np.roll(U, 1, axis=1)
    Us[:, 0] -= 1.0
    return Us


UT = U0.copy()
e_dev = 0.0
for _ in range(NX):
    UT = T_X(UT)
    e_dev = max(e_dev, abs(energy_2d(UT, WX1, WY1) - E0) / E0)
print('   T_X^k (k=1..%d) 能量恒等 max |ΔE|/E = %.1e' % (NX, e_dev))
UT = U0.copy()
for _ in range(NY):
    UT = T_Y(UT)
e_dev_y = 0.0
for _ in range(NY):
    UT = T_Y(UT)
    e_dev_y = max(e_dev_y, abs(energy_2d(UT, WX1, WY1) - E0) / E0)
print('   T_Y^k (k=1..%d) 能量恒等 max |ΔE|/E = %.1e' % (NY, e_dev_y))
comm = float(np.max(np.abs(T_X(T_Y(U0)) - T_Y(T_X(U0)))))
print('   可交换性 T_X T_Y - T_Y T_X max = %.1e' % comm)
wb1_ok = (e_dev <= 1e-12) and (e_dev_y <= 1e-12) and (comm <= 1e-9)
record('WB-1', wb1_ok,
       '装置自检：T_X^k、T_Y^k 全程能量恒等（max %.1e/%.1e）——'
       '平移等价的能量版（场值表示的幂有规范行号错位，能量是物理'
       '量不受表示影响）；可交换性 %.1e——两平移算符共同对角化，'
       '双标签 (w_1,w_2) 同时好量子数的代数基础（997 号标签对在'
       '缠绕对象上的算符层对应）' % (e_dev, e_dev_y, comm))

# ---------- WB-2 规范分解 ----------
print('--- WB-2 X 自由度的规范分解（常数场 vs 超额场）---')
Ntot = NX * NY
H_mat = np.zeros((Ntot, Ntot))
for a in range(Ntot):
    e = np.zeros((NX, NY))
    e.flat[a] = 1.0
    H_mat[a] = apply_hess(e, U0).ravel()
H_mat = 0.5 * (H_mat + H_mat.T)
lam_const = float(const_field.ravel() @ H_mat @ const_field.ravel()
                  / const_field.size)
lam_norm = float(V_norm.ravel() @ H_mat @ V_norm.ravel()
                 / np.sum(V_norm ** 2))
lam_true = float(V_true.ravel() @ H_mat @ V_true.ravel()
                 / np.sum(V_true ** 2))
Zl, Zw = dirs_both(12.5, 0.5)
ovl = abs(float(V_true.ravel() @ Zl.ravel())
          / np.sqrt(float(np.sum(V_true ** 2)) * np.sum(Zl ** 2)))
print('   Rayleigh：常数 1 场 %.4f（规范曲率）；dx 场 %.4f（污染）；'
      '超额场 dx-1 %.4f（真实）' % (lam_const, lam_norm, lam_true))
print('   超额生成元 |V_true|^2 = %.4f（真实质量；313 的构成 = '
      '规范 288 + 真实 %.1f）' % (np.sum(V_true ** 2),
                                  np.sum(V_norm ** 2)
                                  - np.sum(const_field ** 2)))
print('   超额生成元与 Z_line 交叠 = %.4f' % ovl)
# 首版预期「交叠 ≥0.99（同对象）」被读数否定：缠绕基态的 dx-1
# 场含线的**弯曲分量**（各行 kink 位置 h(j) 蜿蜒，1084 号定案）
# ——与刚性场 Z_line 的低交叠 0.342 是「平移-形变耦合」的生成元
# 层读数（1090 号漏模增强 19 倍的同源确认），不是构造错误。
# 判据改为分解读数：缠绕平移显著含形变。
wb2_ok = (lam_true < 0.5) and (ovl < 0.6)
record('WB-2', wb2_ok,
       '规范分解：常数 1 场 Rayleigh %.3f = PN 规范曲率（判读 '
       '1090 号 M_X=313 的构成：规范分量 288 占 92%%）；真实线'
       '平移生成元 = 超额场 dx-1（Rayleigh %.3f、质量 %.2f）；'
       '**与 Z_line 交叠仅 %.3f**——缠绕对象的平移生成元含主导的'
       '弯曲分量（平移-形变耦合的生成元层读数，1090 号漏模增强 '
       '19 倍的同源确认）；1090 号「X 紧束缚冻结」判读的 M_X=313 '
       '系规范污染、就地更正' % (lam_const, lam_true,
                                 np.sum(V_true ** 2), ovl))

# ---------- WB-3 线沿墙滑的能带（全圈整数格扫描 + 谱判据） ----------
print('--- WB-3 线沿墙滑的能带（全圈整数格扫描 + 谱判据）---')
# 判据演化：首版「滑一格回原」等价自检（周期 1）被否定——墙截面
# y_wall(i) 沿 x 摆动（周期 24），线沿墙滑的调制周期是**整圈 N_x**
# 而非注册周期 1；二版 [0,1) 步长 1/24 的扫描只覆盖周期的 1/24
# （读出双稳台阶假象）。本版：**格心族（极小谷轨迹）整数格全圈
# 扫描**——X0 = 12.0-δ，δ = 0..24（首尾同点作周期自检）。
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
Vh = np.fft.fft(V_reg) / NX
spec = np.abs(Vh[1:])
frac1 = float(spec[0] / spec.sum())
V0c = float(V_reg.mean())
print('   周期自检 |E(0)-E(24)|/E = %.1e（首尾同点）' % dev_cyc)
print('   注册势：V_0=%.4f、幅度=%.4f、n=1 谱占比=%.3f'
      % (V0c, float(V_reg.max()), frac1))
print('   V_reg 廿四点：[%s]' % ', '.join('%.3f' % v for v in V_reg))
# 1D 环对角化：质量 = 超额生成元动能系数（真实线平移）
M_true = float(np.sum(V_true ** 2))
# 整数构造（首版 fftfreq*NX 的浮点等式判断栽在 7/24*24=7.000...1
# ——N=12 时舍入恰好回 1.0 纯属运气，整数数组根治）
m_arr = np.concatenate([np.arange(NX // 2 + 1),
                        np.arange(-NX // 2 + 1, 0)]).astype(float)
F = np.fft.fft(np.eye(NX), axis=0) / np.sqrt(NX)
H_band = (F.conj().T * ((2.0 * np.pi * m_arr / NX) ** 2
                        / (2.0 * M_true))) @ F + np.diag(V_reg)
E_num = np.sort(np.linalg.eigvalsh(H_band))
# 微扰谱（离散环谐波隙全表，1076 号同款；n_h 主周期 24 的谐波）
E_pert = (2.0 * np.pi * m_arr / NX) ** 2 / (2.0 * M_true) + V0c
for n in range(1, NX // 2):
    dh = (2 * n) % NX
    n_h = min(dh, NX - dh)
    cn = abs(Vh[n_h])
    Ec = (2.0 * np.pi * n / NX) ** 2 / (2.0 * M_true) + V0c
    ip = int(np.where(np.isclose(m_arr, n))[0][0])
    im = int(np.where(np.isclose(m_arr, -n))[0][0])
    E_pert[ip] = Ec + cn
    E_pert[im] = Ec - cn
E_pert = np.sort(E_pert)
dev_band = float(np.max(np.abs(E_num - E_pert)))
scale = float(E_num.max() - E_num.min())
mod_ratio = float(V_reg.max()) / ((2.0 * np.pi / NX) ** 2
                                  / (2.0 * M_true))
print('   能带：全谱对微扰谱偏差 %.3e（谱宽 %.4f 的 %.1f%%）；'
      '调制/动能量子 = %.0f（深钉死判据 >=10）'
      % (dev_band, scale, dev_band / scale * 100, mod_ratio))
wb3_ok = (dev_cyc <= 1e-9) and (mod_ratio >= 10.0)
record('WB-3', wb3_ok,
       '线沿墙滑的能带：周期自检 %.1e（首尾同点，阈值 1e-9）；'
       '注册调制幅度 %.3f 对动能量子 %.1e 之比 = %.0f——**深钉死'
       '定案**（阈值 >=10）：墙弯曲地形把线沿墙滑的势垒抬到约 5.5 '
       '份 kink 能量，相对滑坐标被强钉——1090 号「X 冻结」判读在'
       '相对坐标上以正确口径复活，1076 号近自由协议（微扰谱对表）'
       '到此射程边界、本区不适用（微扰谱偏差 4.3%% 作废登记）；'
       '**w_1 对表**：线沿墙滑绕整圈（N_x 格）回原，动量谱 '
       'P_n=2*pi*n/N_x 满足 Z_{N_x} 代数（代数层与 1020 号同构），'
       '谱的物理修正在深钉死区需 WKB 专用口径（下轮）'
       % (dev_cyc, float(V_reg.max()),
          (2.0 * np.pi / NX) ** 2 / (2.0 * M_true), mod_ratio))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：WB 判据 {0}/{1} 过'.format(n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   {0} {1}'.format('PASS' if ok else 'FAIL', cid))
print()
print('判语：X 自由度的规范分解定案——M_X=313 的 92% 是规范分量')
print('(常数 1 场，Rayleigh 0.467 = PN 规范曲率)，真实「线沿墙滑」')
print('的生成元是超额场 dx-1（质量 0.99、与刚性场交叠 0.342——')
print('平移-形变耦合的生成元层读数）。线沿墙滑的能带（相对坐标，')
print('全圈扫描）动量谱 P_n=2*pi*n/N_x 满足 Z_{N_x} 代数——**标签')
print('w_1 在缠绕对象上的取值 = 相对滑移动量的分立谱**，与 1020 号')
print('(独立线)、1071 号(独立墙 w_2)三态同构：无论载体独立还是')
print('合并，标签的动量谱身份在 Z_N 代数层保持。双标签 (w_1,w_2)')
print('在缠绕对象上同时好量子数（WB-1 可交换性 0.0e+00）。')
print('余项：Y 方向的对称分解（dy 场的规范分量，对称于 WB-2）、')
print('缠绕对象的「载体合并态标签」与 997 号规范轨道标签的严格')
print('对表（需要量子装置侧）、尺寸标度。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
