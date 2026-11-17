# -*- coding: utf-8 -*-
"""第 1869 号：攻坚计划 S1——多模系统最优方向定义（theta*）三候选判据轮。

背景：路径版对齐度定义（相对本征相位的一阶圆矩实部）只在单模档有定义
（theta* = omega0*t）。多模系统的参考方向有三候选，本轮给出响应表供
M1 裁决点使用（攻坚计划 S1；定义选择属作者裁决，本轮不代选）。

三候选（多模场景 q(t)=A1·cos(w1·t)+A2·cos(w2·t)，模相位构造场景下解析已知）：
  甲 主模锁定     D = f(<cos(theta_main − w1·t)>_tau)，次模不进入
  乙 总信号相对   D = f(<cos(Theta − w1·t)>_tau)，Theta 为 Hilbert 解析相位
  丙 能量加权合成 D = f(<w1·cos(dθ1) + w2·cos(dθ2)>_tau)，w_k=能量权重，
                  dθ1≡0、dθ2=(w2−w1)·t；f(x)=(1+x)/2 与单模定义平移一致

判据先于实现写定（2026-11-18 判据设计，对象类型：定义性质判据族）：
  D1 单模退化     p=0（次模占比零）三候选全读 1，偏差 <1e-10。
  D2 次模响应     p 扫描下乙、丙读数须随 p 单调变化（响应非零）；
                  甲预期恒 1（次模失明）——判「射程限制」登记，非实现错误。
  D3 有界性       全候选全构型 D ∈ [0,1]。
  D4 分歧实例化   至少一类构型下三候选读数极差 >0.1——「多模定义不唯一」
                  实例化（第 1748 号 A3 同型做法），供 M1 裁决。
  D5 恒真对照     丙的权重反转（次模为主权重）读数须显著变化（差>0.1）
                  ——区分力对照。

模型单位：w1=1，w2=1.3（Δw=0.3），E=1，窗口=2 个 w1 周期（64 点，
步长 1/32 周期），总长 60 周期（约 18 个拍周期，时均充分收敛）。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import hilbert

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

W1, W2 = 1.0, 1.3
PER1 = 2 * np.pi / W1
DT = PER1 / 32
WIN = 64
N_T = 60 * 32
T = np.arange(N_T) * DT


def slide_mean(sig, win=WIN):
    return np.convolve(sig, np.ones(win) / win, mode='valid')


def d_from_cos(cm):
    return (1 + cm) / 2


def candidate_signals(p, dw=W2 - W1):
    """构造两模信号与三候选的 D 轨迹（时均读数）。返回各候选末端时均。"""
    a1 = np.sqrt(2 * (1 - p))
    a2 = np.sqrt(2 * p)
    q = a1 * np.cos(W1 * T) + a2 * np.cos(W2 * T)
    theta1 = W1 * T
    theta2 = W2 * T
    theta_star = W1 * T

    # 甲：主模锁定
    d_jia = d_from_cos(slide_mean(np.cos(theta1 - theta_star)))

    # 乙：总信号解析相位相对 w1·t
    ana = hilbert(q)
    theta_tot = np.angle(ana)
    d_yi = d_from_cos(slide_mean(np.cos(theta_tot - theta_star)))

    # 丙：能量加权合成
    w1, w2 = 1 - p, p
    d_bing = d_from_cos(slide_mean(w1 * np.cos(theta1 - theta_star)
                                   + w2 * np.cos(theta2 - theta_star)))
    return d_jia, d_yi, d_bing


P_GRID = np.round(np.linspace(0.0, 0.5, 6), 2)
reads = {'甲': [], '乙': [], '丙': []}
for p in P_GRID:
    dj, dy, db = candidate_signals(p)
    reads['甲'].append(float(np.mean(dj)))
    reads['乙'].append(float(np.mean(dy)))
    reads['丙'].append(float(np.mean(db)))

# D1 单模退化
c1 = all(abs(reads[k][0] - 1.0) < 1e-10 for k in reads)
# D2 次模响应：乙、丙随 p 单调下降；甲恒 1（射程限制登记）
mono_yi = all(reads['乙'][i] >= reads['乙'][i + 1] - 1e-12 for i in range(len(P_GRID) - 1))
mono_bing = all(reads['丙'][i] >= reads['丙'][i + 1] - 1e-12 for i in range(len(P_GRID) - 1))
blind_jia = all(abs(v - 1.0) < 1e-10 for v in reads['甲'])
c2 = mono_yi and mono_bing and blind_jia
# D3 有界性
all_vals = [v for k in reads for v in reads[k]]
c3 = all(0.0 <= v <= 1.0 for v in all_vals)
# D4 分歧实例化：p=0.5 档三候选极差 >0.1
spread_max = max(reads['甲'][-1], reads['乙'][-1], reads['丙'][-1]) - \
    min(reads['甲'][-1], reads['乙'][-1], reads['丙'][-1])
c4 = spread_max > 0.1
# D5 恒真对照：丙权重反转（设计期修正：p=0.5 权重对称 0.5/0.5，反转无效应——
# 选非对称档 p=0.28，正向 w=(0.72,0.28) 对反转 w=(0.28,0.72)）
p_rev = 0.28
a1 = np.sqrt(2 * (1 - p_rev))
a2 = np.sqrt(2 * p_rev)
cm_fwd = slide_mean((1 - p_rev) * np.cos(W1 * T - W1 * T)
                    + p_rev * np.cos(W2 * T - W1 * T))
cm_rev = slide_mean(p_rev * np.cos(W1 * T - W1 * T)
                    + (1 - p_rev) * np.cos(W2 * T - W1 * T))
db_fwd_read = float(np.mean(d_from_cos(cm_fwd)))
db_rev_read = float(np.mean(d_from_cos(cm_rev)))
c5 = abs(db_rev_read - db_fwd_read) > 0.1

verdicts = [
    ('D1 单模退化', c1, f"p=0 三候选 {reads['甲'][0]:.6f}/{reads['乙'][0]:.6f}/{reads['丙'][0]:.6f}"),
    ('D2 次模响应', c2, f"乙 {reads['乙'][0]:.3f}→{reads['乙'][-1]:.3f}、丙 {reads['丙'][0]:.3f}→{reads['丙'][-1]:.3f} 单调；甲恒 1（次模失明，射程限制）"),
    ('D3 有界性', c3, f"全候选全档 ∈[{min(all_vals):.3f},{max(all_vals):.3f}]"),
    ('D4 分歧实例化', c4, f"p=0.5 档三候选 {reads['甲'][-1]:.3f}/{reads['乙'][-1]:.3f}/{reads['丙'][-1]:.3f}，极差 {spread_max:.3f}"),
    ('D5 恒真对照', c5, f"p=0.28 丙正向 w=(0.72,0.28) 读数 {db_fwd_read:.3f} 对反转 w=(0.28,0.72) 读数 {db_rev_read:.3f}，差 {abs(db_rev_read - db_fwd_read):.3f}"),
]
n_pass = sum(1 for _, ok, _ in verdicts if ok)
print(f"判据 {n_pass}/{len(verdicts)}")
for name, ok, detail in verdicts:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
print("p 扫描读数表：")
for k in reads:
    print(f"  {k}: " + " ".join(f"{v:.3f}" for v in reads[k]))

# ---------- 出图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
for k, mk in zip(reads, ['o', 's', '^']):
    ax.plot(P_GRID, reads[k], mk + '-', label=f'候选{k}')
ax.set_xlabel('次模能量占比 p')
ax.set_ylabel(r'$\tilde D$ 时均读数')
ax.set_title('三候选对次模的响应表（M1 裁决输入）')
ax.legend(fontsize=9)
ax = axes[1]
t_v = T[WIN - 1:] / PER1
a1 = np.sqrt(2 * 0.72)
a2 = np.sqrt(2 * 0.28)
q = a1 * np.cos(W1 * T) + a2 * np.cos(W2 * T)
ana = hilbert(q)
n = min(len(t_v), 2000)
ax.plot(t_v[:n], q[:n], lw=0.7, label='两模叠加信号（p=0.28）')
ax.plot(t_v[:n], np.abs(ana)[:n], lw=1.2, label='解析包络')
ax.set_xlabel('t / 主模周期')
ax.set_title('最小多模场景：拍频包络')
ax.legend(fontsize=9)
fig.suptitle('第 1869 号：多模最优方向定义三候选判据轮（攻坚计划 S1）', fontsize=13)
fig.tight_layout()
fig.savefig('images/图-第1869号-多模最优方向三候选.png', dpi=150)
print('图已出：images/图-第1869号-多模最优方向三候选.png')
