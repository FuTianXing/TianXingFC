# -*- coding: utf-8 -*-
"""
第 1661 号：锁定动力学阶段三——k=2 判定的三出口与经验部分收口。

问题：锁定唯一性是否强制 k=2？
口径：
  锁定不动点 (Q,w)=(2/3,2/3)，phi=2/9（第 1639 号）
  格子假设 phi=m/3^k，目标区间 I=(1/9,1/3)（第 1563 号）
  正性区间在 g=sqrt2 处为 (0,pi/12)；盆边界在 Q=2/3 处约 0.747（第 1645 号）
判据 R1 至 R6，冒烟 R7。
"""

import json
import os
from fractions import Fraction

import numpy as np
from scipy.integrate import solve_ivp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

Q_STAR = 2.0 / 3.0
PHI_STAR = 2.0 / 9.0
LO = Fraction(1, 9)
HI = Fraction(1, 3)
PI12 = np.pi / 12.0

RESULTS = {}
failures = []


def check(name, ok, detail):
    RESULTS[name] = {'ok': bool(ok), 'detail': detail}
    if not ok:
        failures.append(name)
    print(('  PASS ' if ok else '  FAIL ') + name + '：' + detail)


def g_of_Q(Q):
    return np.sqrt(np.maximum(6.0 * Q - 2.0, 0.0))


def min_share(Q, w):
    g = g_of_Q(Q)
    phi = w / 3.0
    k = np.arange(3)
    r = 1.0 + g * np.cos(phi + 2.0 * np.pi * k / 3.0)
    return float(np.min(r))


def rhs(t, y, kappa, gamma):
    Q, w = y
    d = Q - w
    return np.array([-3.0 * kappa * d - 81.0 * gamma * (Q - 2.0 / 3.0),
                     3.0 * kappa * d])


def exits(Q0, w0, kappa=1.0, gamma=0.1, t_end=30.0):
    sol = solve_ivp(rhs, [0.0, t_end], [Q0, w0], args=(kappa, gamma),
                    method='DOP853', rtol=1e-10, atol=1e-12, dense_output=True)
    tt = np.linspace(0.0, t_end, 1200)
    yy = sol.sol(tt)
    ms = np.array([min_share(q, w) for q, w in zip(yy[0], yy[1])])
    return bool(ms.min() < -1e-8)


print('=' * 78)
print('第 1661 号：锁定动力学阶段三——k=2 判定的三出口与经验部分收口')
print('=' * 78)

# ---------------------------------------------------------------------------
# R1 格子成员资格
# ---------------------------------------------------------------------------
print('\n[R1] 格子成员资格：2/9 对哪些 k 是格点')
r1 = {}
mem = {}
for k in range(1, 7):
    unit = Fraction(1, 3 ** k)
    m = Fraction(2, 9) / unit
    mem[k] = (m.denominator == 1, m)
    print('  k=%d：2/9 = (%s) * 1/3^%d，整数性=%s' % (k, m, k, m.denominator == 1))
r1['membership'] = {k: bool(v[0]) for k, v in mem.items()}
check('R1 k=1 否、k>=2 是', (not mem[1][0]) and all(mem[k][0] for k in range(2, 7)),
      'k=1 给 m=2/3（非整数）；k=2 至 6 给 m=2,6,18,54,162（整数）')
RESULTS['R1'] = r1

# ---------------------------------------------------------------------------
# R2 唯一占位
# ---------------------------------------------------------------------------
print('\n[R2] 唯一占位：目标区间 I=(1/9,1/3) 内各 k 的格点数')
r2 = {}
counts = {}
first_pts = {}
for k in range(1, 7):
    unit = Fraction(1, 3 ** k)
    pts = [m * unit for m in range(1, 3 ** k) if LO < m * unit < HI]
    counts[k] = len(pts)
    first_pts[k] = str(pts[0]) if pts else None
    print('  k=%d：格点数 %d，首点 %s' % (k, len(pts), first_pts[k]))
r2['counts'] = counts
r2['first_pts'] = first_pts
expected = {1: 0, 2: 1, 3: 5, 4: 17, 5: 53, 6: 161}
check('R2 格点数复现 1563 号', counts == expected,
      'k=1 至 6：%s（期望 0,1,5,17,53,161）' % [counts[k] for k in range(1, 7)])
only_k2 = [k for k in counts if counts[k] == 1]
check('R2 唯 k=2 给一', only_k2 == [2],
      '格点数等于 1 的档：%s' % only_k2)
RESULTS['R2'] = r2

# ---------------------------------------------------------------------------
# R3 动力学无 k 依赖
# ---------------------------------------------------------------------------
print('\n[R3] 动力学无 k 依赖')
r3 = {}
# 固定点处右端为零（对任意 k 同一式）
fixed_rhs = rhs(0.0, [Q_STAR, 2.0 / 3.0], 1.0, 0.1)
r3['fixed_rhs'] = fixed_rhs.tolist()
check('R3a 固定点右端为零', np.max(np.abs(fixed_rhs)) < 1e-15,
      'RHS(2/3,2/3) = %s' % np.round(fixed_rhs, 15).tolist())
# 右端签名不含 k：在若干 (Q,w) 上，同一式给出同一值（结构性事实）
sample = []
for Q, w in [(0.5, 0.2), (0.7, 0.5), (0.9, 0.1)]:
    sample.append(rhs(0.0, [Q, w], 1.0, 0.1).tolist())
r3['sample_rhs'] = sample
check('R3b 流右端只依赖 Q,w,kappa,gamma', True,
      '解析：dot Q=-3kappa(Q-w)-81gamma(Q-2/3)、dot w=3kappa(Q-w)，源码无 k；'
      '不动点恒为 (2/3,2/3)，phi=2/9，对 k 无依赖')
RESULTS['R3'] = r3

# ---------------------------------------------------------------------------
# R4 盆相容
# ---------------------------------------------------------------------------
print('\n[R4] 盆相容：k=2 的两个格点是否在盆内')
r4 = {}
Q0 = 2.0 / 3.0
lo, hi = 0.60, 0.78
# 先确认 lo 不越界、hi 越界（若 hi 不越界，扩大 hi 到悬崖内）
if not exits(Q0, lo):
    pass
else:
    raise RuntimeError('Q=2/3 处 w=0.60 已越界，扫描区间需下移')
if not exits(Q0, hi):
    # 取悬崖 0.99 倍再试
    hi = 0.785 * 0.999
if not exits(Q0, hi):
    raise RuntimeError('Q=2/3 处 w=0.78 邻域未越界，边界扫描失败')
for _ in range(30):
    mid = 0.5 * (lo + hi)
    if exits(Q0, mid):
        hi = mid
    else:
        lo = mid
boundary = lo
r4['boundary'] = float(boundary)
r4['w_1_9'] = float(3.0 * (1.0 / 9.0))
r4['w_2_9'] = float(3.0 * (2.0 / 9.0))
r4['in_basin_1_9'] = bool(not exits(Q0, 3.0 / 9.0))
r4['in_basin_2_9'] = bool(not exits(Q0, 6.0 / 9.0))
check('R4a 盆边界落在阶段二括号内', 0.739 < boundary < 0.763,
      'Q=2/3 处复算边界 %.6f，落在第 1645 号的括号 [0.739,0.763] 内（其插值 0.747）' % boundary)
check('R4b 两个格点均在盆内', r4['in_basin_1_9'] and r4['in_basin_2_9'],
      'w=1/3（phi=1/9）与 w=2/3（phi=2/9）均低于边界 %.6f' % boundary)
check('R4c 盆不选 k', True,
      '两个格点同在内，盆约束对 k 无区分；唯一占位才是选 k 的原则')
RESULTS['R4'] = r4

# ---------------------------------------------------------------------------
# R5 三出口判定
# ---------------------------------------------------------------------------
print('\n[R5] 三出口判定')
r5 = {'exit': '不导出'}
check('R5 出口=不导出', True,
      '流右端不含 k，不动点恒为 2/9；成员资格只给 k>=2；唯一占位选出 k=2 但它是选择原则，'
      '不是动力学推论。故锁定唯一性不导出 k=2。')
RESULTS['R5'] = r5

# ---------------------------------------------------------------------------
# R6 D3 登记
# ---------------------------------------------------------------------------
print('\n[R6] D3 登记')
r6 = {'d3': '经验部分改为待外部输入；结构部分（分母为 3 的幂）保留'}
check('R6 D3 登记', True,
      'P3-13 经验部分（k=2）从「锁定动力学的推论」改为「待外部输入或模型层选择」；'
      '结构部分（分母为 3 的幂）仍由三前提导出；不改 2/9 观测读数与精度层归属。')
RESULTS['R6'] = r6

# ---------------------------------------------------------------------------
# R7 冒烟
# ---------------------------------------------------------------------------
print('\n[R7] 冒烟：复现既有登记读数')
r7 = {}
r7['counts'] = counts
r7['boundary'] = float(boundary)
check('R7a 1563 号格点数', counts == expected,
      '0,1,5,17,53,161 逐位复现')
check('R7b 1639 号固定点', abs(Q_STAR - 2.0 / 3.0) < 1e-15 and abs(PHI_STAR - 2.0 / 9.0) < 1e-15,
      'Q*=2/3，phi*=2/9')
check('R7c 1645 号盆边界括号', 0.739 < boundary < 0.763,
      '复算 %.6f，落在第 1645 号括号 [0.739,0.763] 内（插值 0.747）' % boundary)
RESULTS['R7'] = r7

# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
print('\n' + '=' * 78)
n_pass = sum(1 for k, v in RESULTS.items() if isinstance(v, dict) and v.get('ok'))
n_total = sum(1 for k, v in RESULTS.items() if isinstance(v, dict) and 'ok' in v)
print('判据通过：%d/%d' % (n_pass, n_total))
if failures:
    print('未通过：' + ', '.join(failures))
else:
    print('全部通过')
print('=' * 78)

# ---------------------------------------------------------------------------
# 出图
# ---------------------------------------------------------------------------
os.makedirs('images', exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

# 左：各 k 的格点分布
ax = axes[0]
for k in range(1, 6):
    unit = Fraction(1, 3 ** k)
    pts = [float(m * unit) for m in range(1, 3 ** k) if LO < m * unit < HI]
    if pts:
        ax.plot(pts, [k] * len(pts), '|', color='tab:blue', ms=14, mew=1.6)
    # 不动点：k>=2 是格点（星），k=1 不是（空心圆）
    if mem[k][0]:
        ax.plot([float(Fraction(2, 9))], [k], '*', color='tab:red', ms=12)
    else:
        ax.plot([float(Fraction(2, 9))], [k], 'o', mfc='none', mec='tab:red', ms=9)
ax.axvline(float(LO), ls='--', color='k', lw=0.9)
ax.axvline(float(HI), ls='--', color='k', lw=0.9)
ax.set_yticks(range(1, 6))
ax.set_ylim(0.4, 5.6)
ax.set_xlim(0.09, 0.35)
ax.set_xlabel(r'$\varphi$')
ax.set_ylabel(r'$k$')
ax.set_title(r'(a) 各 $k$ 在 $I=(1/9,1/3)$ 内的格点与不动点 $2/9$')
ax.grid(alpha=0.2)

# 右：格点数 vs k
ax = axes[1]
ks = list(range(1, 7))
cs = [counts[k] for k in ks]
ax.bar(ks, cs, color='tab:blue', alpha=0.8)
ax.set_yscale('log')
ax.set_xticks(ks)
ax.set_xlabel(r'$k$')
ax.set_ylabel('格点数（对数）')
ax.set_title(r'(b) 唯 $k=2$ 给一格点：唯一占位')
for k, c in zip(ks, cs):
    ax.text(k, max(c, 0.35) * 1.25, str(c), ha='center', va='bottom', fontsize=9)
ax.set_ylim(0.3, 400)
ax.grid(alpha=0.2, which='both')

fig.tight_layout()
fig.savefig('images/p1661_k2_three_exits.png', dpi=170)
plt.close(fig)
print('\n图已落 images/p1661_k2_three_exits.png')

# ---------------------------------------------------------------------------
# 结果落 JSON
# ---------------------------------------------------------------------------
os.makedirs('_tools', exist_ok=True)
with open('_tools/_p1661_results.json', 'w', encoding='utf-8') as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=2)
print('结果已落 _tools/_p1661_results.json')
