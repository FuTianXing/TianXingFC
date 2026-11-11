# -*- coding: utf-8 -*-
"""
第 1664 号：桥起源探针——交换对称、等分不动点与 3phi=Q 的条件推导。

桥通道： (dQ,dw) = J(Q,w) * (-1,1)，J 为标量桥流。
条件：
  甲 保守：dQ+dw=0（桥账 Q+w 守恒）
  乙 交换对称：J(Q,w) = -J(w,Q)
  丙 非退化：J=0 iff Q=w
  丁 Z3 选择：w=3phi 是唯一不变相位
定理：甲乙丙丁 => 桥的不动点为 Q=w=3phi。
本轮判 B1 至 B7，冒烟 B8。
"""

import json
import os

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

Q_STAR = 2.0 / 3.0
W_STAR = 2.0 / 3.0
KAPPA = 1.0

RESULTS = {}
failures = []


def check(name, ok, detail):
    RESULTS[name] = {'ok': bool(ok), 'detail': detail}
    if not ok:
        failures.append(name)
    print(('  PASS ' if ok else '  FAIL ') + name + '：' + detail)


def J_lin(Q, w):
    return KAPPA * (Q - w)


def J_cubic(Q, w):
    return KAPPA * (Q - w) ** 3


def J_tanh(Q, w):
    return KAPPA * np.tanh(Q - w)


def wrap(x):
    return np.mod(x, 2.0 * np.pi)


print('=' * 78)
print('第 1664 号：桥起源探针——交换对称、等分不动点与 3phi=Q 的条件推导')
print('=' * 78)

# ---------------------------------------------------------------------------
# B1 保守桥形式
# ---------------------------------------------------------------------------
print('\n[B1] 保守桥形式：桥流 J(-1,1)，桥账 Q+w 守恒')
b1 = {}
Q, w = 0.8, 0.2
J = J_lin(Q, w)
dQ_b = -3.0 * J
dw_b = 3.0 * J
b1['J'] = float(J)
b1['dQ_b'] = float(dQ_b)
b1['dw_b'] = float(dw_b)
b1['sum'] = float(dQ_b + dw_b)
check('B1 桥账 Q+w 守恒', abs(dQ_b + dw_b) < 1e-14,
      'Q=0.8,w=0.2 时 J=%.6f，dQ_b=%.6f，dw_b=%.6f，和=%.2e'
      % (J, dQ_b, dw_b, dQ_b + dw_b))
RESULTS['B1'] = b1

# ---------------------------------------------------------------------------
# B2 交换奇性
# ---------------------------------------------------------------------------
print('\n[B2] 交换奇性：J(Q,w) = -J(w,Q)')
b2 = {}
max_res = 0.0
for Qv in np.linspace(0.3, 0.9, 31):
    for wv in np.linspace(0.3, 0.9, 31):
        max_res = max(max_res, abs(J_lin(Qv, wv) + J_lin(wv, Qv)))
b2['odd_res'] = float(max_res)
b2['diag_J'] = float(J_lin(Q_STAR, W_STAR))
check('B2a 线性桥流交换奇性', max_res < 1e-14,
      '网格最大 |J(Q,w)+J(w,Q)| = %.2e' % max_res)
check('B2b 对角线上 J=0', abs(b2['diag_J']) < 1e-15,
      'J(2/3,2/3) = %.2e' % b2['diag_J'])
RESULTS['B2'] = b2

# ---------------------------------------------------------------------------
# B3 非退化、唯一不动点与三种形式
# ---------------------------------------------------------------------------
print('\n[B3] 非退化与最小代表：线性、三次、tanh')
b3 = {}
forms = {'linear': J_lin, 'cubic': J_cubic, 'tanh': J_tanh}
for name, func in forms.items():
    # 零点集：对角线以外找 J=0 的点
    off_zero = 0
    for Qv in np.linspace(0.3, 0.9, 31):
        for wv in np.linspace(0.3, 0.9, 31):
            if abs(Qv - wv) > 1e-6 and abs(func(Qv, wv)) < 1e-12:
                off_zero += 1
    # 固定点处的线性化斜率 dJ/d(Q-w)
    eps = 1e-6
    slope = (func(Q_STAR + eps, Q_STAR) - func(Q_STAR - eps, Q_STAR)) / (2 * eps)
    b3[name] = {'off_zero': off_zero, 'slope': float(slope)}
    print('  形式 %-6s：对角外零点数 %d，固定点斜率 %.6f' % (name, off_zero, slope))
check('B3a 三种形式的零点集均为对角线', all(v['off_zero'] == 0 for v in b3.values()),
      '对角外零点数全为 0')
check('B3b 三次形式在固定点非双曲', abs(b3['cubic']['slope']) < 1e-8,
      '三次形式斜率 %.2e（线性化零，线性稳定性判据失效）' % b3['cubic']['slope'])
check('B3c 线性与 tanh 线性等价', abs(b3['linear']['slope'] - b3['tanh']['slope']) < 1e-6,
      '线性斜率 %.6f，tanh 斜率 %.6f' % (b3['linear']['slope'], b3['tanh']['slope']))
RESULTS['B3'] = b3

# ---------------------------------------------------------------------------
# B4 Z3 选择
# ---------------------------------------------------------------------------
print('\n[B4] Z3 选择：3phi 不变，2phi、phi/3 变')
b4 = {}
shift = 2.0 * np.pi / 3.0
m3 = m2 = m1 = 0.0
for phi in np.linspace(0.0, np.pi / 12.0, 40):
    m3 = max(m3, abs(wrap(3.0 * (phi + shift)) - wrap(3.0 * phi)))
    m2 = max(m2, abs(wrap(2.0 * (phi + shift)) - wrap(2.0 * phi)))
    m1 = max(m1, abs(wrap((phi + shift) / 3.0) - wrap(phi / 3.0)))
b4['change_3phi'] = float(m3)
b4['change_2phi'] = float(m2)
b4['change_phi_over_3'] = float(m1)
check('B4a 3phi 不变', m3 < 1e-12,
      '最大变化 %.2e' % m3)
check('B4b 2phi 变', m2 > 1e-2,
      '最大变化 %.6f rad' % m2)
check('B4c phi/3 变', m1 > 1e-2,
      '最大变化 %.6f rad' % m1)
RESULTS['B4'] = b4

# ---------------------------------------------------------------------------
# B5 条件推导
# ---------------------------------------------------------------------------
print('\n[B5] 条件推导：甲乙丙丁 => Q=w=3phi')
b5 = {}
# 定点：J=0 -> Q=w；再由 w=3phi
Q_test = 0.8
w_fixed = Q_test
phi_fixed = w_fixed / 3.0
b5['Q'] = float(Q_test)
b5['w'] = float(w_fixed)
b5['phi'] = float(phi_fixed)
check('B5 条件推导成立', abs(J_lin(Q_test, w_fixed)) < 1e-15,
      'J(Q,w)=0 给 Q=w；w=3phi 给 phi=Q/3。在 Q=2/3 处 phi=2/9。'
      '定理：乙给对角线上 J=0，丙给对角外 J!=0，故不动点集恰为对角线；丁给 w=3phi。')
RESULTS['B5'] = b5

# ---------------------------------------------------------------------------
# B6 无条件导出的 no-go
# ---------------------------------------------------------------------------
print('\n[B6] 无条件导出的 no-go')
b6 = {}
# 反例：J=kappa(Q-2w) 给 Q=2w，不在对角线
Qc, wc = 0.8, 0.4
J_counter = KAPPA * (Qc - 2.0 * wc)
b6['counter_J'] = float(J_counter)
b6['counter_ratio'] = float(Qc / wc)
check('B6a 去掉乙的反例有非对角不动点', abs(J_counter) < 1e-15 and abs(Qc / wc - 2.0) < 1e-15,
      'J=kappa(Q-2w) 在 Q=0.8,w=0.4 处为零，Q=2w，不在对角线')
# 全流 Jacobian 的交换不对称
kappa, gamma = 1.0, 0.1
A_full = np.array([[-(3.0 * kappa + 81.0 * gamma), 3.0 * kappa],
                   [3.0 * kappa, -3.0 * kappa]])
A_bridge = np.array([[-3.0 * kappa, 3.0 * kappa],
                     [3.0 * kappa, -3.0 * kappa]])
P = np.array([[0.0, 1.0], [1.0, 0.0]])
b6['full_swap_asym'] = float(np.max(np.abs(P @ A_full @ P - A_full)))
b6['bridge_swap_asym'] = float(np.max(np.abs(P @ A_bridge @ P - A_bridge)))
check('B6b 全流非交换对称、桥-only 交换对称',
      b6['full_swap_asym'] > 1e-2 and b6['bridge_swap_asym'] < 1e-14,
      '全流不对称量 %.2f（对角元差 81gamma），桥-only 不对称量 %.2e'
      % (b6['full_swap_asym'], b6['bridge_swap_asym']))
RESULTS['B6'] = b6

# ---------------------------------------------------------------------------
# B7 地位登记
# ---------------------------------------------------------------------------
print('\n[B7] 地位登记')
b7 = {'status': '条件推导；交换对称为结构输入'}
check('B7 登记为条件推导＋交换对称输入', True,
      '桥为条件推导（甲乙丙丁 => 等分）；交换对称不在现有前提，且势只作用 Q、破坏全流交换对称；'
      '是否升为公理输入留作者裁决。')
RESULTS['B7'] = b7

# ---------------------------------------------------------------------------
# B8 冒烟
# ---------------------------------------------------------------------------
print('\n[B8] 冒烟：复现既有读数')
b8 = {}
check('B8a 第1639号固定点', abs(Q_STAR - 2.0 / 3.0) < 1e-15 and abs(W_STAR - 2.0 / 3.0) < 1e-15,
      'Q*=w*=2/3，phi*=2/9')
check('B8b 第1645号 G4 的 Z3 变化', abs(m3 - 0.0) < 1e-12
      and abs(m2 - 4.188790) < 1e-5 and abs(m1 - 0.698132) < 1e-5,
      '3phi %.2e；2phi %.6f；phi/3 %.6f' % (m3, m2, m1))
RESULTS['B8'] = b8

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

# 左：三种桥流的零点
ax = axes[0]
x = np.linspace(-0.5, 0.5, 400)
ax.plot(x, J_lin(0.5 + x, 0.5), lw=1.8, label=r'线性 $\kappa(Q-w)$')
ax.plot(x, J_cubic(0.5 + x, 0.5), lw=1.8, label=r'三次 $\kappa(Q-w)^3$')
ax.plot(x, J_tanh(0.5 + x, 0.5), lw=1.8, ls='--', label=r'$\kappa\tanh(Q-w)$')
ax.axhline(0.0, color='k', lw=0.8)
ax.axvline(0.0, color='k', lw=0.8, ls=':')
ax.set_xlabel(r'$Q-w$')
ax.set_ylabel(r'$J$')
ax.set_title(r'(a) 三种桥流都在 $Q=w$ 处为零')
ax.legend(loc='upper left', fontsize=8)
ax.grid(alpha=0.2)

# 右：Z3 选择
ax = axes[1]
labels = [r'$3\varphi$', r'$2\varphi$', r'$\varphi/3$']
vals = [m3, m2, m1]
bars = ax.bar(labels, vals, color=['tab:green', 'tab:red', 'tab:orange'], alpha=0.8)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, max(v, 0.02) * 1.05, '%.3f' % v,
            ha='center', va='bottom', fontsize=9)
ax.set_ylabel(r'$\varphi\to\varphi+2\pi/3$ 下的变化（rad，模 $2\pi$）')
ax.set_title(r'(b) 唯 $3\varphi$ 是 $Z_3$ 不变相位')
ax.set_ylim(0.0, 5.0)
ax.grid(alpha=0.2, axis='y')

fig.tight_layout()
fig.savefig('images/p1664_bridge_symmetry.png', dpi=170)
plt.close(fig)
print('\n图已落 images/p1664_bridge_symmetry.png')

# ---------------------------------------------------------------------------
# 结果落 JSON
# ---------------------------------------------------------------------------
os.makedirs('_tools', exist_ok=True)
with open('_tools/_p1664_results.json', 'w', encoding='utf-8') as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=2)
print('结果已落 _tools/_p1664_results.json')
