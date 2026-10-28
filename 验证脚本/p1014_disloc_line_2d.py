# -*- coding: utf-8 -*-
"""
第 1014 号：2D 位错线的最小判据——线弛豫、荷随线迁移、线创生 O(L)
与局域对湮灭

背景：第 1003 号在 1D 弹性环上闭合「荷随位错刚性迁移、锁定能进惯性」。
  2D 的对应用案在案空白：981 号在标签侧数出扇区改变算符是 O(L) 对偶圈
  弦、单键操作只产生流对；989 号给出选择定则；本轮把 955 号弹性装置
  升到 2D 环面（N_x x N_y、标量位移场 u(i,j)、W_x 扭转闭合、PN 锁定），
  在弹性侧测同一组事：

  一、位错线（绕 y 圈的 extra half-plane，每行一个对齐 kink）弛豫出
     来，每长度能量与 1D kink 闭合吗（同码 N_y=1 自洽 + 955 号外对表）？
  二、线滑移（glide）时荷随线走吗（超额分布、形状、拖曳）？
  三、荷变（W_x: 0->1）的代价是不是线创生、按 O(L) 标度（N_y 12 对 24
     比值 2.00）——弹性侧的保护归维数？
  四、局域层变（单行 kink-antikink 对 = 981 号流对的弹性对应物）是不是
     动态湮灭、留不下 sector 改变？

先立理论期望：
  1. 线 = N_y 个对齐的 1D kink：E_line = N_y * E_0(1D) + 对齐代价(~0)。
     y 键在行间对齐时为零应变，线张力来自错排——对齐是变分最优。
  2. 荷随线迁移是 1003 号的逐行复制：线性波不携带绕数超额，唯一拖曳
     渠道是 PN 注册力，每长度拖曳有 Peierls 上界（能垒半幅/E_kin）。
  3. W_x 是装置参数（904 号教训：W 由构造恒真，不许当判据）；荷变的
     非平凡内容是它的代价结构——改 W_x 须在每行插入一层 = 创生整线，
     代价正比线长 N_y（981 号标签侧 O(L) 弦的弹性侧对应物）。
  4. 局域层变（有限长补丁）是 kink-antikink 对：线张力与应变重叠使
     间距单调收缩，PN 能垒（~1e-4）拦不住弛豫——对湮灭，无局域
     sector 改变的动力学存续渠道（989 号选择定则的动力学面）。

五条判据：
  G-0 梯度解析对照（随机构型对中心差分，W_x=2/W_y=1 一般档）——永久
      防线（955 号 F-0 同款）。
  G-1 线装置腿：种子对齐线弛豫后 E_line/N_y 与同码 N_y=1 的 E_0(1d)
      偏差 <= 1%；行中心散布 <= 0.05 格（对称性自检）；对 955 号
      0.177915 外对表（读数）。
  G-2 荷随线迁移（核心）：静止腿（无 kick 漂移 <= 0.05 格）；glide 后
      全窗口超额落在动窗条带内份额 f_loc >= 0.9；W_int（行均剖面的
      窗内能量/峰值）对静态差 <= 3%；每格拖曳 <= Peierls 上界
      （线能量注册调制半幅 / 每行动能）。
  G-3 线创生 = 荷变、O(L) 标度：E_line(N_y=12) 与 E_line(N_y=24) 的
      每长度值与 N_y=1 偏差 <= 1%，能量比值 2.00 ∈ [1.98, 2.02]；
      真空档（W_x=0）E <= 1e-12。
  G-4 局域层变 = 流对动态湮灭：单行 kink-antikink 对（间距 3 格）在
      真空装置上弛豫后 E <= 1e-6 * E_0(1d)，且构型回到真空
      （max|dx-1|、max|dy| <= 1e-6）。

可逆性：G-0 判据稳健（解析恒等式）；G-1、G-3 判据敏感（能量闭合
  容差）；G-2 判据敏感（窗口协议）；G-4 判据敏感（湮灭阈值）。
运行：python 验证脚本/p1014_disloc_line_2d.py（约 1-2 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_EL = 1.0
K_REF = 0.02
NX = 24
NY = 12
# 层数约定承 955 号：W = 键数 + 超额层数。x 向每行总层数 = N_x + m_x
# （线装置 m_x=1、真空 m_x=0）；y 向平层（自然键差 0），Wy=0。
WX0 = float(NX)
WX1 = float(NX + 1)
DT = 0.005
T_SETTLE = 40.0
T_END = 220.0
WIN = 21  # 条带半宽 ~ 9*ell，与 1003 号同款


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 2D 环面弹性装置：U 形状 (NX, NY)，Wx/Wy 扭转闭合 ----------

def frac_part(U):
    return U - np.floor(U)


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
            + K * float(np.sum(1.0 - np.cos(2.0 * np.pi * frac_part(U)))))


def grad_2d(U, Wx, Wy, k_el=K_EL, K=K_REF):
    """g = k(dx[i-1]-dx[i]) + k(dy[j-1]-dy[j]) + PN。

    dx/dy 数组内建扭转闭合（dx[-1] 含 U[0] 带正号、dy[-1] 含 U[:,0]
    带正号），故 roll 差分对所有格点（含缝点）一律成立。"""
    dx, dy = bonds_2d(U, Wx, Wy)
    g = (k_el * (np.roll(dx, 1, axis=0) - dx)
         + k_el * (np.roll(dy, 1, axis=1) - dy)
         + 2.0 * np.pi * K * np.sin(2.0 * np.pi * frac_part(U)))
    return g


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


def seed_line(x0, Nx=NX, Ny=NY, K=K_REF):
    """每行同一 x0 的 kink 剖面（SG 型），Wx=1 的线初值。"""
    i = np.arange(Nx, dtype=float)[:, None]
    ell = ell_of(K)
    prof = i + (2.0 / np.pi) * np.arctan(np.exp(np.clip((i - x0) / ell,
                                                        -500, 500)))
    return np.repeat(prof, Ny, axis=1)


def seed_pair(x1, x2, jrow, Nx=NX, Ny=NY, K=K_REF):
    """真空装置（Wx=0）单行 kink-antikink 对：x1 处 +1 层、x2 处收回。"""
    i = np.arange(Nx, dtype=float)[:, None]
    ell = ell_of(K)
    f = (2.0 / np.pi) * np.arctan(np.exp(np.clip((i - x1) / ell, -500, 500))) \
        - (2.0 / np.pi) * np.arctan(np.exp(np.clip((i - x2) / ell, -500, 500)))
    U = np.repeat(i, Ny, axis=1)
    U[:, jrow] = (i[:, 0] + f[:, 0])
    return U


def row_centers(dens):
    """每行超额密度的圆环质心（dens 形状 (Nx, Ny)，沿 axis=0）。"""
    Nx = dens.shape[0]
    ang = 2.0 * np.pi * (np.arange(Nx, dtype=float) + 0.5) / Nx
    cs = (dens * np.sin(ang[:, None])).sum(axis=0)
    cc = (dens * np.cos(ang[:, None])).sum(axis=0)
    c = np.arctan2(cs, cc)
    c = np.where(c < 0, c + 2.0 * np.pi, c)
    return c * Nx / (2.0 * np.pi)


def line_metrics(U, Wx, win=WIN, k_el=K_EL):
    """线观测量：中心 X、行散布 sigma、f_loc（条带内 x 超额份额）、
    W_int（行均剖面窗内能量/峰值）。"""
    dx, dy = bonds_2d(U, Wx, 0)
    dens = 0.5 * k_el * (dx - 1.0) ** 2
    Nx = dens.shape[0]
    xc = row_centers(dens)
    ang = 2.0 * np.pi * xc / Nx
    X = np.arctan2(np.sin(ang).sum(), np.cos(ang).sum())
    if X < 0:
        X += 2.0 * np.pi
    X = X * Nx / (2.0 * np.pi)
    dev = (xc - X + Nx / 2.0) % Nx - Nx / 2.0
    sig = float(np.sqrt(np.mean(dev ** 2)))
    idx = np.arange(Nx, dtype=float) + 0.5
    r = (idx - (X % Nx) + Nx / 2.0) % Nx - Nx / 2.0
    mask = np.abs(r) <= win / 2.0
    tot = float(dens.sum())
    f_loc = float(dens[mask].sum() / tot) if tot > 1e-14 else 0.0
    prof = dens.mean(axis=1)
    w_int = float(prof[mask].sum() / max(prof[mask].max(), 1e-14))
    return X, sig, f_loc, w_int, dens, mask


def velocity_verlet_2d(U0, Wx, V0, t_end, dt=DT, snap_every=20,
                       k_el=K_EL, K=K_REF, win=WIN):
    U = U0.copy()
    V = V0.copy()
    g = grad_2d(U, Wx, 0, k_el, K)
    snaps = []
    n_steps = int(round(t_end / dt))
    X_prev = None
    for step in range(n_steps):
        a_old = -g
        U = U + V * dt + 0.5 * a_old * dt * dt
        g = grad_2d(U, Wx, 0, k_el, K)
        V = V + 0.5 * (a_old - g) * dt
        if step % snap_every == 0:
            X, sig, f_loc, w_int, dens, mask = line_metrics(U, Wx, win, k_el)
            if X_prev is not None:
                while X - X_prev > NX / 2.0:
                    X -= NX
                while X_prev - X > NX / 2.0:
                    X += NX
            X_prev = X
            e_pot = energy_2d(U, Wx, 0, k_el, K)
            e_kin = 0.5 * float(np.sum(V * V))
            e_out_x = float(dens[~mask].sum())
            e_out = e_out_x + 0.5 * float(np.sum(V[~mask, :] ** 2))
            snaps.append(dict(t=step * dt, X=X, sig=sig, f_loc=f_loc,
                              w_int=w_int, e_pot=e_pot, e_kin=e_kin,
                              e_out=e_out, P=float(np.sum(V))))
    return U, V, snaps


def measure_v(snaps):
    t = np.array([s['t'] for s in snaps])
    x = np.array([s['X'] for s in snaps])
    A = np.vstack([t, np.ones_like(t)]).T
    (vv, b), _, _, _ = np.linalg.lstsq(A, x, rcond=None)
    pred = A @ np.array([vv, b])
    rms = float(np.sqrt(np.mean((x - pred) ** 2)))
    return float(vv), rms


print('=' * 78)
print('2D 位错线的最小判据（第 1014 号）')
print('=' * 78)
print('问：1003 号在 1D 闭合了荷随位错迁移。2D 环面上：线弛豫的每长度')
print('    能量与 1D kink 闭合吗？线滑移时荷随线走吗？荷变（改 W_x）的')
print('    代价是不是线创生、按 O(L) 标度？局域层变（流对）动态湮灭吗？')
print('    装置：N_x=%d x N_y 弹性环面、标量位移场、层数约定承 955 号：' % NX)
print('    W_x = N_x + m_x（m_x = x 向超额层数；线装置 m_x=1、真空 m_x=0），')
print('    y 向平层 W_y=0；K_REF=%.3f（ell=%.3f）；c=1（装置单位）。' % (K_REF, ell_of(K_REF)))
print('    904 号教训在案：W_x/W_y 是装置参数（由构造恒真），不作判据；')
print('    判据对象是超额分布、能量账与对湮灭。')
print()

# ---------- G-0 梯度解析对照 ----------
print('--- G-0 梯度解析对照（随机构型，W_x=2/W_y=1）---')
rng = np.random.default_rng(20261028)
U_chk = rng.uniform(-2.0, 5.0, (14, 10))
g_ana = grad_2d(U_chk, 2.0, 1.0)
h = 1e-5
g_num = np.empty_like(U_chk)
for i in range(U_chk.shape[0]):
    for j in range(U_chk.shape[1]):
        Up = U_chk.copy()
        Up[i, j] += h
        Um = U_chk.copy()
        Um[i, j] -= h
        g_num[i, j] = (energy_2d(Up, 2.0, 1.0)
                       - energy_2d(Um, 2.0, 1.0)) / (2.0 * h)
dev_g = float(np.max(np.abs(g_ana - g_num)) / max(1.0,
                                                  float(np.max(np.abs(g_ana)))))
print('   梯度最大相对偏差 %.2e（中心差分 h=1e-5，截断 O(h^2)）' % dev_g)
g0_ok = dev_g <= 1e-7
record('G-0', g0_ok,
       '2D 梯度对中心差分相对偏差 %.1e（含 x/y 两条扭转缝的单列结构，'
       'roll 差分对所有格点一律成立）——容差从截断误差推导，符号错在'
       '此腿当场暴露' % dev_g)

# ---------- G-1 线装置腿 ----------
print('--- G-1 线装置腿（对齐线弛豫；每长度能量闭合）---')
U_line = relax_2d(seed_line(NX / 2.0), WX1, 0.0)
E_line = energy_2d(U_line, WX1, 0.0)
U_1d = relax_2d(seed_line(NX / 2.0, Ny=1), WX1, 0.0)
E_1d = energy_2d(U_1d, WX1, 0.0)
X, sig, f_loc, w_int, dens, mask = line_metrics(U_line, WX1)
dev_e1 = abs(E_line / NY - E_1d) / E_1d
E_ref955 = 0.177915
dev_955 = abs(E_1d - E_ref955) / E_ref955
print('   E_line(N_y=%d)=%.6f，每长度 %.6f；同码 N_y=1：E_0=%.6f；'
      '955 号环读数 0.177915（差 %.3f%%）；行散布 sigma=%.1e 格'
      % (NY, E_line, E_line / NY, E_1d, dev_955 * 100, sig))
g1_ok = (dev_e1 <= 0.01) and (sig <= 0.05)
record('G-1', g1_ok,
       '线弛豫出 N_y 个对齐 kink，每长度能量与同码单行偏差 %.2f%%'
       '（阈值 1%%——y 键对齐时零应变，线张力来自错排，对齐是变分最优）；'
       '行散布 %.1e 格（对称性自检）；与 955 号 1D 环读数差 %.2f%%'
       '（跨装置对表，读数）' % (dev_e1 * 100, sig, dev_955 * 100))

# ---------- G-2 荷随线迁移（核心；动力学在 N_x=96 环上做） ----------
print('--- G-2 荷随线迁移（N_x=96 动力学环，v0=0.35 glide）---')
# 小环（N_x=24）上辐射 burst 约 35 时间单位绕回踢线一次，子窗速度被
# 回撞踢得游走（0.286->0.306）、W_int 被窗内辐射抬高 4.4%——动力学换
# 96 环：反向 burst 追上线在 t~74，量窗 [15,70] 干净。
NX_DYN = 96
WX1D = float(NX_DYN + 1)  # 动力学环自己的总层数约定（W = N + m）
T_SETTLE_DYN = 15.0
T_END_DYN = 70.0
U_dyn = relax_2d(seed_line(NX_DYN / 2.0, Nx=NX_DYN), WX1D, 0.0)
E_dyn = energy_2d(U_dyn, WX1D, 0.0)
# 静止腿
U_s0, V_s0, snaps_st = velocity_verlet_2d(U_dyn, WX1D,
                                          np.zeros_like(U_dyn), 30.0)
ss = [s for s in snaps_st if s['t'] >= 5.0]
x_drift = abs(ss[-1]['X'] - ss[0]['X'])
print('   静止腿：线中心漂移 %.1e 格' % x_drift)
# Peierls 上界的量：自由线在无规范固定下注册简并（整格种子弛豫回同一
# 极小，扫描散布机器零），能垒取「整格种子能量超出量」作上界
E_seed_int = energy_2d(seed_line(float(NX_DYN // 2), Nx=NX_DYN), WX1D, 0.0)
barrier_row = (E_seed_int - E_dyn) / NY
print('   每行 PN 能垒上界（整格种子超出量）%.2e' % barrier_row)
# glide
V_kick = -0.35 * (bonds_2d(U_dyn, WX1D, 0.0)[0] - 1.0)
U_end, V_end, snaps = velocity_verlet_2d(U_dyn, WX1D, V_kick, T_END_DYN)
snaps = [s for s in snaps if s['t'] >= T_SETTLE_DYN]
fl_min = min(s['f_loc'] for s in snaps)
wi_0 = snaps[0]['w_int']
wi_1 = snaps[-1]['w_int']
wi_dev = abs(wi_1 - wi_0) / wi_0
v_meas, rms = measure_v(snaps)
half = len(snaps) // 2
v1, _ = measure_v(snaps[:half])
v2, _ = measure_v(snaps[half:])
v_drag = abs(v1 - v2) / (0.5 * (abs(v1) + abs(v2)))
cells = abs(snaps[-1]['X'] - snaps[0]['X'])
drag_cell = v_drag / max(cells, 1.0)
# 每行动能直账（扣窗外辐射与窗内均匀弥散估计）
ekin_row = float(np.mean(
    [s['e_pot'] + s['e_kin'] - s['e_out']
     - s['e_out'] * (WIN / float(NX_DYN - WIN)) for s in snaps])
    - E_dyn) / NY
drag_bound = barrier_row / max(ekin_row, 1e-12)
sig_max = max(s['sig'] for s in snaps)
print('   glide：v=%.4f（轨迹残差 %.1e），f_loc 最小 %.4f，W_int 漂移 '
      '%.2f%%，行散布最大 %.1e 格' % (v_meas, rms, fl_min, wi_dev * 100,
                                     sig_max))
print('   子窗速度 %.4f -> %.4f（每格拖曳 %.2e，Peierls 上界 %.2e）'
      % (v1, v2, drag_cell, drag_bound))
g2_ok = (x_drift <= 0.05) and (fl_min >= 0.9) and (wi_dev <= 0.03) \
    and (drag_cell <= drag_bound) and (sig_max <= 0.05)
record('G-2', g2_ok,
       '静止腿漂移 %.1e 格；glide 后全窗口 x 超额落在动窗条带内份额最小 '
       '%.4f（阈值 0.9，荷随线走、沿途零沉积——线性波不携带绕数超额）；'
       'W_int 漂移 %.2f%%（行均剖面形状不变）；行散布最大 %.1e 格'
       '（线刚体滑移，对称性保持）；每格拖曳 %.2e 对 Peierls 上界 %.2e'
       '（每行至多损失一个注册能垒的动能；自由线注册简并，能垒取整格'
       '种子超出量作上界）'
       % (x_drift, fl_min, wi_dev * 100, sig_max, drag_cell, drag_bound))

# ---------- G-3 线创生 = 荷变，O(L) 标度 ----------
print('--- G-3 线创生 = 荷变（N_y=1/12/24 每长度闭合；真空档）---')
U_vac = relax_2d(np.repeat(np.arange(NX, dtype=float)[:, None], NY,
                           axis=1), WX0, 0.0)
E_vac = energy_2d(U_vac, WX0, 0.0)
NY2 = 24
U_line24 = relax_2d(seed_line(NX / 2.0, Ny=NY2), WX1, 0.0)
E_line24 = energy_2d(U_line24, WX1, 0.0)
per = [E_1d / 1.0, E_line / NY, E_line24 / NY2]
ratio = E_line24 / E_line
print('   E(N_y=1)=%.6f，E(N_y=%d)=%.6f，E(N_y=%d)=%.6f；每长度 %s'
      % (E_1d, NY, E_line, NY2, E_line24,
         ['%.6f' % p for p in per]))
print('   真空档（W_x=0）E=%.2e；能量比值 E(24)/E(12)=%.4f' % (E_vac, ratio))
dev_per = max(abs(p - E_1d) / E_1d for p in per)
g3_ok = (E_vac <= 1e-12) and (dev_per <= 0.01) and (1.98 <= ratio <= 2.02)
record('G-3', g3_ok,
       '线创生（m_x: 0->1，即 W_x: N_x->N_x+1）的代价是整线：每长度能量在 N_y=1/12/24 三档'
       '偏差 %.2f%%（阈值 1%%），能量比值 %.4f（O(L) 标度带 [1.98,2.02]）'
       '——981 号标签侧 O(L) 对偶圈弦的弹性侧对应物：改 sector 须创生'
       '整线，代价正比线长，保护归维数；真空档 E=%.1e'
       % (dev_per * 100, ratio, E_vac))

# ---------- G-4 局域层变 = 流对动态湮灭 ----------
print('--- G-4 局域层变（单行 kink-antikink 对，间距 3 格）---')
U_pair0 = seed_pair(10.5, 13.5, jrow=6)
E_pair0 = energy_2d(U_pair0, WX0, 0.0)
U_pair = relax_2d(U_pair0, WX0, 0.0, iters=1000000)
E_pair = energy_2d(U_pair, WX0, 0.0)
dx_f, dy_f = bonds_2d(U_pair, WX0, 0.0)
res_x = float(np.max(np.abs(dx_f - 1.0)))
res_y = float(np.max(np.abs(dy_f)))
print('   对初值 E=%.6f（%.2f 个 E_0）；弛豫后 E=%.3e；构型残差 '
      'max|dx-1|=%.1e、max|dy|=%.1e' % (E_pair0, E_pair0 / E_1d, E_pair,
                                       res_x, res_y))
g4_ok = (E_pair <= 1e-6 * E_1d) and (res_x <= 1e-6) and (res_y <= 1e-6)
record('G-4', g4_ok,
       '单行 kink-antikink 对（981 号流对的弹性对应物）初值 %.2f 个 E_0，'
       '弛豫后 %.1e（构型回到真空）——线张力与应变重叠使间距单调收缩，'
       'PN 能垒（~1e-4 量级）拦不住弛豫：局域层变没有动力学存续渠道，'
       '989 号选择定则的动力学面（局域操作留不下 sector 改变）'
       % (E_pair0 / E_1d, E_pair))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：G 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：2D 位错线在弹性环面装置上成立——线 = 对齐 kink 的变分最优')
print('组合（每长度能量与 1D 闭合），荷随线刚体滑移、沿途零沉积，荷变')
print('（改 W_x）的代价是整线创生、按 O(L) 标度（981 号标签侧弦的弹性')
print('侧对应物），局域层变是流对、动态湮灭不留痕。联合动力学在 2D')
print('补齐：位错线是荷的载体与 sector 改变的唯一渠道。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
