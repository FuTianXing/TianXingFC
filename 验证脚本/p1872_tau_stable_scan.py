# -*- coding: utf-8 -*-
"""第 1872 号：攻坚计划 S2——窗口 τ 的稳定档扫描与协议定值。

背景：M1 裁决（Q3 协议层先行）落地后，丙主定义的读数对窗口长度 τ 的
稳定档须扫描定值，τ 定值以协议层登记（射程声明），体系内 u–τ 换算式
（第 1754 号框架）出来后按口径变更流程替换。

系统：两模构造场景（复用第 1869 号资产），ω1=1、ω2=1.3（Δω=0.3），
p（次模能量占比）三档 {0.1, 0.28, 0.5}。丙主定义：
  D = (1 + <cos(Δθ2)>_τ · w2)_τ / 2，其中 w2=p，Δθ2 = Δω·t
（主模项 cos(Δθ1)=cos(0)=1 恒定，解析可并）。

解析锚（本判据轮最强判据）：余弦的窗均值有闭式
  <cos(Δω·s)>_τ, s∈[t−τ,t] = cos(Δω·(t−τ/2)) · sinc(Δω·τ/2)
其中 sinc(x)=sin(x)/x。滑动平均（窗右端对齐 t）须逐点吻合此式。

判据先于实现写定（2026-11-18 判据设计，对象类型：协议稳定性判据族）：
  T1 解析锚     短窗档 τ=2 周期（Δω·τ/2≈0.942），滑动平均与解析闭式
                逐点吻合（偏差 <1e-10，双精度地板）。恒真检验：解析式
                换 sinc 参数错一半应 FAIL。
  T2 长窗收敛   τ 充分大后三档 p 读数收敛到闭式 (2−p)/2（偏差 <0.01）。
  T3 稳定档存在 敏感度 S(τ)=|dD/dln τ|（相邻档差分）在 τ≥16 周期档
                全部 <0.02/十倍程；给出稳定档区间。
  T4 区分力     稳定档内 p 三档读数两两差 ≥0.05（τ 定值不抹掉物理信号）。
  T5 协议定值   从 T2/T3 取稳定档中段的 τ 并以射程声明登记
                （登记为输出，非判据；射程 = 稳定档区间）。

排除段协议：时均读数取全轨迹滑动平均的均值（总长 ≥ 600 主模周期，
含 ≥ 28 个拍周期，长窗档时均充分收敛）。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

W1, W2 = 1.0, 1.3
DW = W2 - W1
PER1 = 2 * np.pi / W1
DT = PER1 / 32
P_GRID = [0.1, 0.28, 0.5]
TAU_GRID = [2, 4, 8, 16, 32, 64, 128]   # 主模周期
N_T = 600 * 32
T = np.arange(N_T) * DT

COS_DW = np.cos(DW * T)                  # 次模相位差余弦（解析已知）
SINC_ERR_MAX = 0.0

# T1 解析锚：τ=2 周期档逐点对照。
# 设计期修正一：连续 sinc 与离散卷积之间差 Dirichlet 核效应（64 点窗的离散
# 误差 O(1/64)≈1.5%，即首跑实测偏差 1.49e-2 的来源），解析锚改用离散序列
# 的精确闭式（Dirichlet 核）：
#   (1/M)·Σ_{i=0..M−1} cos(Δω(n+i)Δt) = [sin(M·Δω·Δt/2)/(M·sin(Δω·Δt/2))]
#                                       · cos(Δω·(n+(M−1)/2)·Δt)
# 设计期修正二：恒真对照的偏差打印误把 bool 格式化为浮点（显示 0.00e+00 引发
# 误读），改为打印实际最大偏差。
tau_pts = 2 * 32
M = tau_pts
kernel = np.ones(M) / M
num = np.convolve(COS_DW, kernel, mode='valid')
n_arr = np.arange(len(num))
# 窗 [n, n+M−1] 的均值，相位中心 (n+(M−1)/2)·Δt
dirichlet = (np.sin(M * DW * DT / 2) / (M * np.sin(DW * DT / 2))) * \
    np.cos(DW * (n_arr + (M - 1) / 2) * DT)
k1_err = float(np.max(np.abs(num - dirichlet)))
c1 = k1_err < 1e-10
# 恒真检验：Dirichlet 参数错半（M/2）应 FAIL
dirichlet_wrong = (np.sin(M / 2 * DW * DT / 2) / (M / 2 * np.sin(DW * DT / 2))) * \
    np.cos(DW * (n_arr + (M / 2 - 1) / 2) * DT)
k1_wrong = float(np.max(np.abs(num - dirichlet_wrong)))
c1_wrong = k1_wrong < 1e-10

# T2 长窗收敛：τ 扫描三档 p 的时均读数
reads = {p: [] for p in P_GRID}
for tau_per in TAU_GRID:
    pts = tau_per * 32
    kernel = np.ones(pts) / pts
    cm = np.convolve(COS_DW, kernel, mode='valid')
    cm_mean = float(np.mean(cm))          # 全轨迹时均（长轨迹）
    for p in P_GRID:
        reads[p].append((1 + (1 - p) * 1.0 + p * cm_mean) / 2)

c2_err = max(abs(reads[p][-1] - (2 - p) / 2) for p in P_GRID)
c2 = c2_err < 0.01

# T3 稳定档：敏感度 |dD/dln τ|（相邻档差分 / Δln τ）
sens = {}
stable = []
for i in range(1, len(TAU_GRID)):
    dln = np.log(TAU_GRID[i] / TAU_GRID[i - 1])
    row = []
    for p in P_GRID:
        row.append(abs(reads[p][i] - reads[p][i - 1]) / dln)
    sens[(TAU_GRID[i - 1], TAU_GRID[i])] = max(row)
for (lo, hi), s in sens.items():
    if s < 0.02 and lo >= 16:
        stable.append((lo, hi))
c3 = len(stable) >= 2

# T4 区分力：稳定档内 p 三档两两差 ≥0.05
mid = 32
idx_mid = TAU_GRID.index(mid)
diffs = [abs(reads[p][idx_mid] - reads[q][idx_mid])
         for i, p in enumerate(P_GRID) for q in P_GRID[i + 1:]]
c4 = min(diffs) >= 0.05

# K5 等价：输出定值
tau_pick = 32
pick_range = f"τ∈[{stable[0][0]},{stable[-1][1]}] 主模周期" if stable else "无稳定档"

verdicts = [
    ('T1 解析锚', c1, f"τ=2 周期档逐点最大偏差（Dirichlet 精确闭式）{k1_err:.2e}；恒真对照（参数错半）实际偏差 {k1_wrong:.2e}，{'对照异常无区分力' if c1_wrong else '正确触发'}"),
    ('T2 长窗收敛', c2, f"τ=128 周期档三档读数 {[round(reads[p][-1], 4) for p in P_GRID]} 对闭式 {[round((2 - p) / 2, 4) for p in P_GRID]}，最大偏差 {c2_err:.2e}"),
    ('T3 稳定档存在', c3, f"敏感度表 {({f'{a}-{b}': round(v, 4) for (a, b), v in sens.items()})}；稳定档 {stable}"),
    ('T4 区分力', c4, f"τ=32 档 p 三档读数 {[round(reads[p][idx_mid], 3) for p in P_GRID]}，最小两两差 {min(diffs):.3f}"),
]
n_pass = sum(1 for _, ok, _ in verdicts if ok)
print(f"判据 {n_pass}/{len(verdicts)}")
for name, ok, detail in verdicts:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
print(f"协议定值：τ*={tau_pick} 主模周期，射程 {pick_range}（Q3 协议层先行）")

# ---------- 出图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax = axes[0]
for p, mk in zip(P_GRID, ['o', 's', '^']):
    ax.plot(TAU_GRID, reads[p], mk + '-', label=f'p={p}')
ax.axhline([ (2 - p) / 2 for p in P_GRID][-1], color='gray', ls=':', lw=0.8)
ax.axvspan(16, 128, alpha=0.15, color='C2', label='稳定档（T3）')
ax.set_xscale('log', base=2)
ax.set_xlabel(r'窗口 $\tau$（主模周期，对数轴）')
ax.set_ylabel(r'$\tilde D$ 时均读数')
ax.set_title('读数对 τ 的收敛与稳定档')
ax.legend(fontsize=8)

ax = axes[1]
labels = [f'{a}-{b}' for (a, b) in sens]
vals = list(sens.values())
colors = ['C2' if s < 0.02 else 'C3' for s in vals]
ax.bar(labels, vals, color=colors)
ax.axhline(0.02, color='k', ls='--', lw=0.8, label='稳定阈 0.02')
ax.set_ylabel(r'$\max_p |\Delta\tilde D / \Delta\ln\tau|$')
ax.set_title('敏感度分档（相邻档差分）')
ax.legend(fontsize=8)

fig.suptitle('第 1872 号：S2 窗口 τ 稳定档扫描与协议定值', fontsize=13)
fig.tight_layout()
fig.savefig('images/图-第1872号-窗口稳定档扫描.png', dpi=150)
print('图已出：images/图-第1872号-窗口稳定档扫描.png')
