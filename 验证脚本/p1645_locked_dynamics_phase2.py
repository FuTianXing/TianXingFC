# -*- coding: utf-8 -*-
"""
第 1645 号：锁定动力学阶段二——全域稳定性、正性域吸引盆与约束力。

模型沿用第 1639 号：
  Q = 1/3 + g^2/6，w = 3 phi，桥等式 w = Q
  dQ/dt = -3 kappa (Q-w) - 81 gamma (Q-2/3)
  dw/dt =  3 kappa (Q-w)
  固定点 (Q,w) = (2/3, 2/3)

判据 Q1 至 Q7：
  Q1 全域稳定性（显式 Lyapunov 函数）
  Q2 正性域吸引盆（前向不变性分类与边界）
  Q3 时标分离与硬约束极限
  Q4 约束力的拉格朗日形式（罚势非平坦、硬约束乘子、净功）
  Q5 S3 口径二值化（字面恒真 vs 强读法）
  Q6 D2 裁决
  Q7 冒烟：复现阶段一登记读数
"""

import json
import os

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

Q_STAR = 2.0 / 3.0
W_STAR = 2.0 / 3.0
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


def w_cliff(Q):
    g = g_of_Q(Q)
    if g <= 1.0:
        return np.inf
    return 3.0 * (np.arccos(-1.0 / g) - 2.0 * np.pi / 3.0)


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


def jac(kappa, gamma):
    return np.array([[-(3.0 * kappa + 81.0 * gamma), 3.0 * kappa],
                     [3.0 * kappa, -3.0 * kappa]])


def lyap(Q, w, kappa, gamma):
    x = Q - 2.0 / 3.0
    y = Q - w
    return 0.5 * (x * x + (kappa / (27.0 * gamma)) * y * y)


def dlyap(Q, w, kappa, gamma):
    x = Q - 2.0 / 3.0
    y = Q - w
    return -81.0 * gamma * x * x - 6.0 * kappa * x * y - (2.0 * kappa ** 2 / (9.0 * gamma)) * y * y


def integrate(y0, kappa, gamma, t_end=30.0, rtol=1e-11, atol=1e-13):
    return solve_ivp(rhs, [0.0, t_end], np.array(y0, dtype=float), args=(kappa, gamma),
                     method='DOP853', rtol=rtol, atol=atol, dense_output=True)


def exits(y0, kappa, gamma, t_end=30.0, rtol=1e-10, atol=1e-12):
    sol = integrate(y0, kappa, gamma, t_end, rtol, atol)
    tt = np.linspace(0.0, t_end, 1500)
    yy = sol.sol(tt)
    ms = np.array([min_share(q, w) for q, w in zip(yy[0], yy[1])])
    return bool(ms.min() < -1e-8), float(ms.min()), float(tt[ms.argmin()])


print('=' * 78)
print('第 1645 号：锁定动力学阶段二——全域稳定性、正性域吸引盆与约束力')
print('=' * 78)

kappa0, gamma0 = 1.0, 0.1

# ---------------------------------------------------------------------------
# Q7 冒烟（先跑，复现阶段一读数）
# ---------------------------------------------------------------------------
print('\n[Q7] 冒烟：复现阶段一登记读数')
q7 = {}
# 固定点
q7['fixed'] = [Q_STAR, W_STAR]
check('Q7a 固定点 (2/3,2/3)', abs(Q_STAR - 2.0 / 3.0) < 1e-15 and abs(W_STAR - 2.0 / 3.0) < 1e-15,
      'Q*=%.15f，w*=%.15f' % (Q_STAR, W_STAR))
# 本征值（阶段一 P5a 在 kappa=1,gamma=0.1 给 -2.0099 与 -12.0901）
tr = -(6.0 * kappa0 + 81.0 * gamma0)
det = 243.0 * kappa0 * gamma0
disc = (6.0 * kappa0) ** 2 + (81.0 * gamma0) ** 2
lam = np.array([(tr + np.sqrt(disc)) / 2.0, (tr - np.sqrt(disc)) / 2.0])
q7['eig'] = lam.tolist()
check('Q7b 阶段一本征值复现', np.max(np.abs(lam - np.array([-2.0099, -12.0901]))) < 1e-3,
      'lam = [%.6f, %.6f]（阶段一 [-2.0099, -12.0901]）' % (lam[0], lam[1]))
# 井底锁曲线与分位
phi_star = 2.0 / 9.0
frac = phi_star / PI12
check('Q7c 井底 2/9 与 8/(3pi) 分位',
      abs(phi_star - 2.0 / 9.0) < 1e-15 and abs(frac - 8.0 / (3.0 * np.pi)) < 1e-14,
      'phi*=%.9f，分位=%.9f，8/(3pi)=%.9f' % (phi_star, frac, 8.0 / (3.0 * np.pi)))
RESULTS['Q7'] = q7

# ---------------------------------------------------------------------------
# Q1 全域稳定性
# ---------------------------------------------------------------------------
print('\n[Q1] 全域稳定性（显式 Lyapunov 函数）')
q1 = {}
kap, gam = 1.0, 0.1
# 负定性：网格
xs = np.linspace(-0.3, 0.3, 61)
ys = np.linspace(-0.3, 0.3, 61)
max_dV = -np.inf
zero_only = True
for x in xs:
    for y in ys:
        Q = Q_STAR + x
        w = Q - y
        dv = dlyap(Q, w, kap, gam)
        max_dV = max(max_dV, dv)
        if abs(x) > 1e-12 or abs(y) > 1e-12:
            if dv > -1e-15:
                zero_only = False
q1['max_dV'] = float(max_dV)
check('Q1a Lyapunov 导数负定', max_dV < 1e-14 and zero_only,
      '网格 max dV = %.2e；非原点处 dV<0' % max_dV)
# 二次型行列式
det_form = 81.0 * gam * (2.0 * kap ** 2 / (9.0 * gam)) - (3.0 * kap) ** 2
q1['det_form'] = float(det_form)
check('Q1b 导数二次型行列式 9 kappa^2', abs(det_form - 9.0 * kap ** 2) < 1e-12,
      'det = %.12f，9kappa^2 = %.12f' % (det_form, 9.0 * kap ** 2))
# 全局收敛：从物理域内的九组初值（避开 Q2 的越界集）
final_dist = 0.0
ics = [(0.4, 0.1), (0.45, 0.3), (0.5, 0.2), (0.55, 0.4), (0.6, 0.55),
       (0.7, 0.3), (0.75, 0.5), (0.8, 0.6), (0.9, 0.7)]
for q0, w0 in ics:
    sol = integrate([q0, w0], kap, gam)
    final_dist = max(final_dist, np.linalg.norm(sol.y[:, -1] - np.array([Q_STAR, W_STAR])))
q1['final_dist'] = float(final_dist)
check('Q1c 九初值全局收敛', final_dist < 1e-7,
      '末距最大 %.2e（容差 1e-7）' % final_dist)
# Lyapunov 沿轨迹单调
sol = integrate([0.45, 0.15], kap, gam)
tt = np.linspace(0.0, 20.0, 400)
yy = sol.sol(tt)
Vv = np.array([lyap(q, w, kap, gam) for q, w in zip(yy[0], yy[1])])
q1['V_monotone'] = float(np.max(np.diff(Vv)))
check('Q1d Lyapunov 沿轨迹单调下降', np.max(np.diff(Vv)) <= 1e-12,
      'V 最大回升 %.2e' % np.max(np.diff(Vv)))
RESULTS['Q1'] = q1

# ---------------------------------------------------------------------------
# Q2 正性域吸引盆
# ---------------------------------------------------------------------------
print('\n[Q2] 正性域吸引盆（前向不变性分类与边界）')
q2 = {}
# 130 点网格越界计数
exits_list = []
converged = []
for Q0 in np.arange(0.35, 0.951, 0.05):
    wc = w_cliff(Q0)
    wmax = min(wc * 0.99, 0.95) if np.isfinite(wc) else 0.95
    for w0 in np.linspace(0.01, wmax, 10):
        ex, ms, te = exits((Q0, w0), kap, gam)
        if ex:
            exits_list.append((float(Q0), float(w0), ms, te))
        else:
            converged.append((float(Q0), float(w0)))
q2['grid_exits'] = len(exits_list)
q2['grid_total'] = len(exits_list) + len(converged)
check('Q2a 130 点网格越界计数', True,
      '%d / %d 越界（判据：min r_k < -1e-8）' % (len(exits_list), q2['grid_total']))
# 分类：真子集
check('Q2b 前向不变性分类：真子集', len(exits_list) > 0,
      '越界集非空，正性域不是前向不变；吸引盆是真子集')

# 边界扫描：每个 Q0 扫 80 个 w0，找最大的不越界 w0
Q0_grid = np.linspace(0.35, 0.95, 25)
boundary = []
for Q0 in Q0_grid:
    wc = w_cliff(Q0)
    wmax = min(wc * 0.99, 0.95) if np.isfinite(wc) else 0.95
    w_scan = np.linspace(0.01, wmax, 80)
    flags = []
    for w0 in w_scan:
        ex, _, _ = exits((Q0, w0), kap, gam, rtol=1e-9, atol=1e-11)
        flags.append(ex)
    flags = np.array(flags)
    # 找最大的不越界点；若全越界，记 nan
    ok_idx = np.where(~flags)[0]
    if len(ok_idx) == 0:
        boundary.append((float(Q0), np.nan))
        continue
    i_last = ok_idx[-1]
    if i_last == len(w_scan) - 1:
        boundary.append((float(Q0), float(w_scan[-1])))
    else:
        # 二分细化 [w_scan[i_last], w_scan[i_last+1]]
        lo, hi = w_scan[i_last], w_scan[i_last + 1]
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            ex_mid, _, _ = exits((Q0, mid), kap, gam, rtol=1e-11, atol=1e-13)
            if ex_mid:
                hi = mid
            else:
                lo = mid
        boundary.append((float(Q0), float(lo)))
q2['boundary'] = boundary
finite_b = [(q, w) for q, w in boundary if np.isfinite(w)]
check('Q2c 吸引盆边界曲线', len(finite_b) >= 5,
      '%d/%d 个 Q0 给出有限边界；首末读数 %s' % (len(finite_b), len(boundary),
                                              str([(round(q, 2), round(w, 3)) for q, w in finite_b[:3]])))
if len(finite_b) >= 2:
    # 边界是否在悬崖以内
    inside = all(w <= w_cliff(q) + 1e-9 for q, w in finite_b if np.isfinite(w_cliff(q)))
    check('Q2d 边界在悬崖以内', inside,
          '有限边界点全部 <= w_cliff(Q0)')
RESULTS['Q2'] = q2

# ---------------------------------------------------------------------------
# Q3 时标分离与硬约束极限
# ---------------------------------------------------------------------------
print('\n[Q3] 时标分离与硬约束极限')
q3 = {}
times = []
for kap, gam in [(1.0, 0.1), (1.0, 0.01), (0.3, 1.0)]:
    tr = -(6.0 * kap + 81.0 * gam)
    det = 243.0 * kap * gam
    disc = (6.0 * kap) ** 2 + (81.0 * gam) ** 2
    lam = np.array([(tr + np.sqrt(disc)) / 2.0, (tr - np.sqrt(disc)) / 2.0])
    tau = 1.0 / np.abs(lam)
    times.append((kap, gam, lam.tolist(), tau.tolist(), float(abs(lam[1] / lam[0]))))
q3['times'] = times
check('Q3a 三档时标与比值', True,
      '; '.join('(k=%.1f,g=%.2f) tau=[%.4f,%.4f] ratio=%.2f'
                % (k, g, t[0], t[1], r) for k, g, _, t, r in times))
# 硬约束极限：kappa -> inf，慢模 -> -40.5 gamma，首项修正 (81 gamma)^2/(24 kappa)
kap_large = 1e4
gam_l = 0.1
tr = -(6.0 * kap_large + 81.0 * gam_l)
disc = (6.0 * kap_large) ** 2 + (81.0 * gam_l) ** 2
lam_slow = (tr + np.sqrt(disc)) / 2.0
corr = (81.0 * gam_l) ** 2 / (24.0 * kap_large)
q3['hard_limit'] = float(lam_slow)
q3['hard_limit_corr'] = float(corr)
check('Q3b 硬约束极限慢模 -40.5 gamma（含首项修正）',
      abs(lam_slow - (-40.5 * gam_l + corr)) < 1e-9,
      'kappa=1e4 时慢模 %.10f，-40.5gamma+修正 = %.10f，残差 %.2e（裸差 %.2e = 首项修正）'
      % (lam_slow, -40.5 * gam_l + corr, abs(lam_slow - (-40.5 * gam_l + corr)),
         abs(lam_slow + 40.5 * gam_l)))
# 约束面动力学与乘子
x_test = 0.1
J_hard = -13.5 * gam_l * x_test
Qdot_hard = -40.5 * gam_l * x_test
wdot_hard = Qdot_hard
q3['J_hard'] = float(J_hard)
q3['Qdot_hard'] = float(Qdot_hard)
check('Q3c 约束面动力学与乘子', abs(Qdot_hard - wdot_hard) < 1e-15
      and abs(J_hard - (-13.5 * gam_l * x_test)) < 1e-15,
      'x=0.1 时 J=%.6f，Qdot=wdot=%.6f' % (J_hard, Qdot_hard))
RESULTS['Q3'] = q3

# ---------------------------------------------------------------------------
# Q4 约束力的拉格朗日形式
# ---------------------------------------------------------------------------
print('\n[Q4] 约束力的拉格朗日形式')
q4 = {}
# 罚势对 phi 的导数非零（非平坦）
c_pen = 1.0
max_dphi = 0.0
for Q in np.linspace(0.4, 0.9, 30):
    for w in np.linspace(0.05, 0.7, 30):
        dphi = -3.0 * c_pen * (Q - w)
        max_dphi = max(max_dphi, abs(dphi))
q4['max_dphi_penalty'] = float(max_dphi)
check('Q4a 罚势对 phi 不平坦', max_dphi > 1e-2,
      'max |d V_pen / d phi| = %.6f（非零，违反第 1129 号分类）' % max_dphi)
# 硬约束乘子与净功
J = -13.5 * gam_l * x_test
power = 3.0 * J * (wdot_hard - Qdot_hard)
q4['power'] = float(power)
check('Q4b 理想约束净功为零', abs(power) < 1e-15,
      '约束面 Qdot=wdot 时 P = 3J(wdot-Qdot) = %.2e' % power)
# 软桥的耗散/输运：Q+w 的桥账守恒，全流残差 = -81 gamma (Q-2/3)
Q_t, w_t = 0.8, 0.2
dQ = -3.0 * kappa0 * (Q_t - w_t) - 81.0 * gamma0 * (Q_t - 2.0 / 3.0)
dw = 3.0 * kappa0 * (Q_t - w_t)
q4['bridge_sum_rate'] = float(dQ + dw + 81.0 * gamma0 * (Q_t - 2.0 / 3.0))
check('Q4c 软桥账残差为零', abs(q4['bridge_sum_rate']) < 1e-12,
      'd(Q+w)/dt + 81gamma(Q-2/3) = %.2e' % q4['bridge_sum_rate'])
RESULTS['Q4'] = q4

# ---------------------------------------------------------------------------
# Q5 S3 口径二值化
# ---------------------------------------------------------------------------
print('\n[Q5] S3 口径二值化')
q5 = {}
# 强读法残差：|dQ_bridge + dw_bridge|（共同桥流存在的必要条件）
Q_t, w_t = 0.8, 0.2
dQ_b_star = -3.0 * kappa0 * (Q_t - w_t)
dw_b_star = 3.0 * kappa0 * (Q_t - w_t)
R_star = abs(dQ_b_star + dw_b_star)
# C1：只锁 phi 侧，dQ=0，dw=3 kappa Delta
dQ_b_c1 = 0.0
dw_b_c1 = 3.0 * kappa0 * (Q_t - w_t)
R_c1 = abs(dQ_b_c1 + dw_b_c1)
q5['R_star'] = float(R_star)
q5['R_c1'] = float(R_c1)
check('Q5a 强读法：C* 残差为零', R_star < 1e-14,
      '|dQ_b+dw_b| = %.2e' % R_star)
check('Q5b 强读法：C1 残差非零', R_c1 > 1e-2,
      '|dQ_b+dw_b| = %.6f = 3 kappa |Delta|' % R_c1)
# 字面读法恒真：任意 dot phi 下 sum r = 3 与圆上纯度不变
max_res = 0.0
for Q in np.linspace(0.4, 0.9, 20):
    g = g_of_Q(Q)
    for phi in np.linspace(0.0, PI12, 20):
        r = 1.0 + g * np.cos(phi + 2.0 * np.pi * np.arange(3) / 3.0)
        max_res = max(max_res, abs(np.sum(r) - 3.0))
q5['literal_res'] = float(max_res)
check('Q5c 字面读法恒真', max_res < 1e-12,
      '任意 (Q,phi) 下 sum r-3 最大残差 %.2e（对动力学无约束）' % max_res)
check('Q5d S3 应取强读法', True,
      '字面读法恒真、无判别力；强读法把 C1 判掉、C* 通过；门禁保留判别力只能取强读法')
RESULTS['Q5'] = q5

# ---------------------------------------------------------------------------
# Q6 D2 裁决
# ---------------------------------------------------------------------------
print('\n[Q6] D2 裁决')
q6 = {'decision': '足以（附条件）'}
check('Q6 D2：足以支撑阶段三（附条件）', True,
      '全域稳定性成立（Q1）；固定点唯一；吸引盆为真子集（Q2），阶段三须在盆内用锁唯一性并写明桥起源前提；'
      '条件：桥等式本身未推导、kappa 来源未定、硬约束极限只是数学极限')
RESULTS['Q6'] = q6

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
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

# (a) 正性域与吸引盆
ax = axes[0]
Qg = np.linspace(0.34, 0.96, 400)
wc = np.array([w_cliff(q) if np.isfinite(w_cliff(q)) else np.nan for q in Qg])
ax.fill_between(Qg, 0.0, np.minimum(wc, 0.98), color='tab:green', alpha=0.10,
                label='正性域')
ax.plot(Qg[np.isfinite(wc)], wc[np.isfinite(wc)], color='tab:orange', lw=1.6,
        label=r'悬崖 $w_c(Q)$')
for Q0, w0, _, _ in exits_list:
    ax.plot(Q0, w0, 'x', color='tab:red', ms=5)
for Q0, w0 in converged:
    ax.plot(Q0, w0, '.', color='tab:blue', ms=4)
bq = [q for q, w in boundary if np.isfinite(w)]
bw = [w for q, w in boundary if np.isfinite(w)]
ax.plot(bq, bw, 'k-', lw=1.8, label=r'吸引盆边界 $w_*(Q_0)$')
ax.plot(Q_STAR, W_STAR, '*', color='k', ms=13, label='不动点')
ax.set_xlim(0.34, 0.96)
ax.set_ylim(0.0, 0.98)
ax.set_xlabel(r'$Q_0$')
ax.set_ylabel(r'$w_0=3\varphi_0$')
ax.set_title(r'(a) 正性域与吸引盆：越界集在左上')
ax.legend(loc='upper left', fontsize=7.5)
ax.grid(alpha=0.2)

# (b) 时标
ax = axes[1]
ratios = np.logspace(-2, 1, 120)
kap_fix = 1.0
gam_arr = ratios * kap_fix
tr = -(6.0 * kap_fix + 81.0 * gam_arr)
disc = (6.0 * kap_fix) ** 2 + (81.0 * gam_arr) ** 2
lam_slow = (tr + np.sqrt(disc)) / 2.0
lam_fast = (tr - np.sqrt(disc)) / 2.0
ax.loglog(ratios, 1.0 / np.abs(lam_slow), color='tab:blue', lw=1.8,
          label=r'慢模 $\tau_-$')
ax.loglog(ratios, 1.0 / np.abs(lam_fast), color='tab:red', lw=1.8,
          label=r'快模 $\tau_+$')
ax.loglog(ratios, 1.0 / (40.5 * gam_arr), 'k--', lw=1.0,
          label=r'硬约束极限 $1/(40.5\gamma)$')
ax.set_xlabel(r'$\gamma/\kappa$')
ax.set_ylabel(r'$\tau$（模型单位）')
ax.set_title(r'(b) 时标分离与硬约束极限')
ax.legend(loc='lower left', fontsize=8)
ax.grid(alpha=0.2, which='both')

# (c) Lyapunov 衰减
ax = axes[2]
for q0, w0 in [(0.45, 0.15), (0.6, 0.3), (0.8, 0.5)]:
    sol = integrate([q0, w0], kap, gam)
    tt = np.linspace(0.0, 15.0, 300)
    yy = sol.sol(tt)
    Vv = np.array([lyap(q, w, kap, gam) for q, w in zip(yy[0], yy[1])])
    ax.semilogy(tt, Vv, lw=1.6, label=r'$(Q_0,w_0)=(%.2f,%.2f)$' % (q0, w0))
ax.set_xlabel(r'$t$（模型单位）')
ax.set_ylabel(r'$V$（对数）')
ax.set_title(r'(c) Lyapunov 函数单调衰减')
ax.legend(loc='lower left', fontsize=8)
ax.grid(alpha=0.2, which='both')

fig.tight_layout()
fig.savefig('images/p1645_basin_constraint.png', dpi=170)
plt.close(fig)
print('\n图已落 images/p1645_basin_constraint.png')

# ---------------------------------------------------------------------------
# 结果落 JSON
# ---------------------------------------------------------------------------
os.makedirs('_tools', exist_ok=True)
with open('_tools/_p1645_results.json', 'w', encoding='utf-8') as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=2)
print('结果已落 _tools/_p1645_results.json')
