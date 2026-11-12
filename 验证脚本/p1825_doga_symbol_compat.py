# -*- coding: utf-8 -*-
"""第 1825 号：DOGA 定义链轨迹与附件 D 自演化方程的符号级相容性。

判据先于实现写定（2026-11-13 判据设计，对象类型：构型判据族）：
  C1 有界性   四参量轨迹全程 ∈[D_MIN,1]，无 nan/inf。
  C2 D通道    ODE 右端 r_D=αD·D(1-D)−βD·A·D+γD·O·G 与轨迹差分 sign 一致率，
              正参数 27 档取最大。判定标准 ≥0.75（随机基线 0.5）。
  C3 A通道    r_A=αA·A(1-A)+βA·(1-D)·O·G−δ·A·D 与 ΔÃ 的 sign 一致率，
              27 档取最大 ≥0.75。
  C4 区分力   整体反号版 ODE（右端取负）的最高一致率应比正版低 ≥0.15；
              否则判据设计失效（构造恒真）。
  C5 时标不变 时间步减半重采样后一致率变化 <0.05（协议稳定性）。

排除段协议（2026-11-13 设计期修正二）：|ΔX| ≤ 1e-10 的时间点不进符号统计
（双精度噪声地板以下的「稳态零段」）。原设计「10% 极差相对阈」在单调缓变
轨迹上会筛掉全部有效点（每步差分远小于全程极差），量纲不匹配，已废弃。

设计期修正一（信息量）：总长由 40 周期延至 300 周期（约 2.4 个拍周期）。
40 周期内 D̃ 全程单调，符号一致率只含一次符号信息，任何含恒正自限项的
参数档都能拿高一致率，判据无内容；延至 300 周期后 D̃ 以拍频振荡 2.4 轮，
dot(D̃) 正负交替，符号一致率才有区分力。
设计期修正三（对照形式）：反版由「β、γ 反号」改为「右端整体反号」——
β、γ 反号时恒正自限项 αD(1-D) 不反号，反版仍易拿高一致率，对照失效。

设计期预期（可被实现推翻）：
  D̃ 以拍频振荡于约 [0.02, 0.98]（相位差 130° 起漂）；
  Õ 暂态后趋 1；G̃ 持续正；Ã 趋势待数值。
  ODE 是一阶弛豫型（推向不动点），轨迹是振荡型——若 ODE 无法跟踪振荡，
  C2/C3 读数将落在 0.5 与 0.75 之间（低于判定阈），结论登记为
  「弛豫结构与振荡结构失配」，这是本检验预期的信息量所在。

系统：受迫阻尼谐振子 q''+2Γq'+ω0²q=F·cos(ωd·t)，
  ω0=1，Γ=0.1，F=0.5，ωd=1.05（5% 失谐），初值 q=1, q'=0。
总长 300 本征周期，步长 1/32 周期。窗口 64 点（2 周期），与第 1823 号一致。
相位取 Hilbert 解析相位；θ*=ω0·t。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import hilbert

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

W0 = 1.0
GAM = 0.1
FDRIVE = 0.5
WD = 1.05
PER = 2 * np.pi / W0
DT = PER / 32
N_T = 300 * 32
WIN = 64
D_MIN = 1e-3
A_MIN = 1e-3
T = np.arange(N_T) * DT


def drive_trajectory():
    """RK4 积分受迫阻尼振子，返回 q、qd。"""
    q = np.empty(N_T)
    qd = np.empty(N_T)
    q[0], qd[0] = 1.0, 0.0

    def f(t, y):
        return np.array([y[1], FDRIVE * np.cos(WD * t) - 2 * GAM * y[1] - W0 ** 2 * y[0]])

    y = np.array([1.0, 0.0])
    for n in range(N_T - 1):
        k1 = f(T[n], y)
        k2 = f(T[n] + DT / 2, y + DT / 2 * k1)
        k3 = f(T[n] + DT / 2, y + DT / 2 * k2)
        k4 = f(T[n] + DT, y + DT * k3)
        y = y + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        q[n + 1], qd[n + 1] = y
    return q, qd


def window_means(sig, win=WIN):
    kernel = np.ones(win) / win
    return np.convolve(sig, kernel, mode='valid')


def doga_trajectory(q, qd, win=WIN, dt=DT, d_min=D_MIN, a_min=A_MIN):
    """定义链：从 (q,qd) 读四参量轨迹（窗口量，valid 段）。"""
    n_t = len(q)
    t_axis = np.arange(n_t) * dt
    ana = hilbert(q)
    amp = np.abs(ana)
    theta = np.angle(ana)
    theta_star = W0 * t_axis
    cos_mean = window_means(np.cos(theta - theta_star), win)
    d = np.maximum((1 + cos_mean) / 2, d_min)

    energy = 0.5 * qd ** 2 + 0.5 * W0 ** 2 * q ** 2
    p_in = np.maximum(FDRIVE * np.cos(WD * t_axis) * qd, 0.0)
    p_diss = 2 * GAM * qd ** 2

    a_bar = window_means(amp, win)
    e_bar = window_means(energy, win)
    pin_bar = window_means(p_in, win)
    pd_bar = window_means(p_diss, win)
    sig_a = np.sqrt(np.maximum(window_means(amp ** 2, win) - a_bar ** 2, 0.0))

    o = a_bar ** 2 / (a_bar ** 2 + sig_a ** 2)
    g = pin_bar / (pin_bar + W0 * e_bar)
    a = np.maximum(pd_bar / (pd_bar + W0 * e_bar), a_min)
    return dict(d=d, o=o, g=g, a=a, amp=amp[win - 1:], energy=e_bar)


def sign_agreement(traj_x, rate_fn, abs_thr=1e-10):
    """符号一致率。traj_x 的中央差分 vs rate_fn 的符号，排除噪声地板零段。"""
    dx = np.gradient(traj_x)
    mask = np.abs(dx) > abs_thr
    if mask.sum() < 10:
        return 0.0, int(mask.sum())
    r = rate_fn()[mask]
    agree = np.sign(r) == np.sign(dx[mask])
    return float(np.mean(agree)), int(mask.sum())


def grid_best(traj, ch, reverse=False):
    """正参数网格扫一致率。ch='D' 或 'A'。"""
    alphas = betas = gammas = deltas = [0.5, 1.0, 2.0]
    best = (0.0, None)
    d, o, g, a = traj['d'], traj['o'], traj['g'], traj['a']
    if ch == 'D':
        for al in alphas:
            for be in betas:
                for ga in gammas:
                    base = al * d * (1 - d) - be * a * d + ga * o * g
                    rate = lambda: -base if reverse else base
                    acc, n = sign_agreement(d, rate)
                    if acc > best[0]:
                        best = (acc, (al, be, ga, n))
    else:
        for al in alphas:
            for be in betas:
                for de in deltas:
                    base = al * a * (1 - a) + be * (1 - d) * o * g - de * a * d
                    rate = lambda: -base if reverse else base
                    acc, n = sign_agreement(a, rate)
                    if acc > best[0]:
                        best = (acc, (al, be, de, n))
    return best


# ---------- 主流程 ----------
q, qd = drive_trajectory()
traj = doga_trajectory(q, qd)
results = {}

# C1 有界性
vals = np.concatenate([traj['d'], traj['o'], traj['g'], traj['a']])
c1 = np.all(np.isfinite(vals)) and np.all(vals >= D_MIN - 1e-15) and np.all(vals <= 1 + 1e-12)
results['C1'] = (bool(c1), f"min={vals.min():.4f} max={vals.max():.4f}")

# C2 D 通道
best_d = grid_best(traj, 'D')
results['C2'] = best_d
# C3 A 通道
best_a = grid_best(traj, 'A')
results['C3'] = best_a
# C4 区分力：反版
best_d_rev = grid_best(traj, 'D', reverse=True)
best_a_rev = grid_best(traj, 'A', reverse=True)
results['C4'] = (best_d, best_d_rev, best_a, best_a_rev)
# C5 时标不变：步长减半重积分
T_half = np.arange(2 * N_T) * DT / 2


def drive_trajectory_dt(dt, n_t):
    qh = np.empty(n_t)
    qdh = np.empty(n_t)
    qh[0], qdh[0] = 1.0, 0.0
    y = np.array([1.0, 0.0])
    th = np.arange(n_t) * dt
    for n in range(n_t - 1):
        k1 = np.array([y[1], FDRIVE * np.cos(WD * th[n]) - 2 * GAM * y[1] - W0 ** 2 * y[0]])
        k2 = np.array([y[1] + dt / 2 * k1[1],
                       FDRIVE * np.cos(WD * (th[n] + dt / 2)) - 2 * GAM * (y[1] + dt / 2 * k1[1]) - W0 ** 2 * (y[0] + dt / 2 * k1[0])])
        k3 = np.array([y[1] + dt / 2 * k2[1],
                       FDRIVE * np.cos(WD * (th[n] + dt / 2)) - 2 * GAM * (y[1] + dt / 2 * k2[1]) - W0 ** 2 * (y[0] + dt / 2 * k2[0])])
        k4 = np.array([y[1] + dt * k3[1],
                       FDRIVE * np.cos(WD * (th[n] + dt)) - 2 * GAM * (y[1] + dt * k3[1]) - W0 ** 2 * (y[0] + dt * k3[0])])
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        qh[n + 1], qdh[n + 1] = y
    return qh, qdh


qh, qdh = drive_trajectory_dt(DT / 2, 2 * N_T)
traj_h = doga_trajectory(qh, qdh, win=WIN * 2, dt=DT / 2)
best_d_h = grid_best(traj_h, 'D')
results['C5'] = (best_d[0], best_d_h[0])

# ---------- 判据汇总 ----------
verdicts = []
verdicts.append(('C1 有界性', results['C1'][0], results['C1'][1]))
c2 = best_d[0] >= 0.75
verdicts.append(('C2 D通道符号相容', c2,
                 f"最高一致率={best_d[0]:.3f} @ 参数(α,β,γ)={best_d[1][:3]},有效点={best_d[1][3]}"))
c3 = best_a[0] >= 0.75
verdicts.append(('C3 A通道符号相容', c3,
                 f"最高一致率={best_a[0]:.3f} @ 参数(α,β,δ)={best_a[1][:3]},有效点={best_a[1][3]}"))
c4 = (best_d[0] - best_d_rev[0] >= 0.15) and (best_a[0] - best_a_rev[0] >= 0.15)
verdicts.append(('C4 区分力对照', c4,
                 f"D正版 {best_d[0]:.3f} vs 反版 {best_d_rev[0]:.3f}；"
                 f"A正版 {best_a[0]:.3f} vs 反版 {best_a_rev[0]:.3f}"))
c5 = abs(best_d[0] - best_d_h[0]) < 0.05
verdicts.append(('C5 时标不变', c5,
                 f"原步长 {best_d[0]:.3f} vs 半步长 {best_d_h[0]:.3f}，差 {abs(best_d[0] - best_d_h[0]):.4f}"))

n_pass = sum(1 for _, ok, _ in verdicts if ok)
print(f"判据 {n_pass}/{len(verdicts)}")
for name, ok, detail in verdicts:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

# 轨迹读数供注记引用
d0, d1 = traj['d'][0], traj['d'][-1]
print(f"\n轨迹读数：D̃ {d0:.3f}→{d1:.3f}；Õ {traj['o'][0]:.3f}→{traj['o'][-1]:.3f}；"
      f"G̃ {traj['g'][0]:.3f}→{traj['g'][-1]:.3f}；Ã {traj['a'][0]:.3f}→{traj['a'][-1]:.3f}")

# ---------- 出图 ----------
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
t_v = T[WIN - 1:] / PER

ax = axes[0, 0]
ax.plot(t_v, traj['d'], label=r'$\tilde D$')
ax.plot(t_v, traj['o'], label=r'$\tilde O$')
ax.plot(t_v, traj['g'], label=r'$\tilde G$')
ax.plot(t_v, traj['a'], label=r'$\tilde A$')
ax.set_xlabel('t / 本征周期')
ax.set_ylabel('序参量')
ax.set_title('定义链四参量轨迹（受迫振子，5% 失谐）')
ax.legend(fontsize=8)

ax = axes[0, 1]
ax.plot(t_v, traj['amp'], label='|解析信号|')
ax.set_xlabel('t / 本征周期')
ax.set_ylabel('振幅')
ax.set_title('包络：暂态拍频弛豫到稳态')
ax.legend(fontsize=8)

ax = axes[1, 0]
labels = ['C2 D', 'C2 反', 'C3 A', 'C3 反']
vals_b = [best_d[0], best_d_rev[0], best_a[0], best_a_rev[0]]
bars = ax.bar(labels, vals_b, color=['C0', 'C1', 'C2', 'C3'])
ax.axhline(0.5, color='gray', ls=':', lw=0.8, label='随机基线')
ax.axhline(0.75, color='k', ls='--', lw=0.8, label='判定阈')
ax.set_ylim(0, 1.05)
ax.set_ylabel('最高符号一致率')
ax.set_title('正版 vs 反版（区分力对照）')
ax.legend(fontsize=8)

ax = axes[1, 1]
ax.plot(t_v, traj['energy'] / W0, label=r'$\bar E/\omega_0$')
ax.set_xlabel('t / 本征周期')
ax.set_ylabel('窗口平均能量')
ax.set_title('能量弛豫：0.5 → 稳态')
ax.legend(fontsize=8)

fig.suptitle('第 1825 号：DOGA 定义链与附件 D 方程的符号级相容性', fontsize=13)
fig.tight_layout()
fig.savefig('images/图-第1825号-DOGA符号级相容性.png', dpi=150)
print('图已出：images/图-第1825号-DOGA符号级相容性.png')
