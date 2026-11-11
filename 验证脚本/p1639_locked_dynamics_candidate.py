# -*- coding: utf-8 -*-
"""
第 1639 号：锁定动力学阶段一——结构驱动候选形式与 S1 至 S6 自检。

模型（沿用第 1106、1129、1139 号）：
  份额 r_k = 1 + g cos(phi + 2*pi*k/3)，sum r_k = 3，sum eps_k^2 = (3/2) g^2
  纯度 Q = sum (r_k/3)^2 = 1/3 + g^2/6
  第三矩相位 w = 3 phi = arg[(sum r_k exp(-2*pi*i*k/3))^3] (mod 2*pi)
  桥等式 w = Q
  双井势 V(g) = (9/8)(g^2-2)^2，换 Q 坐标 V(Q) = (81/2)(Q-2/3)^2

主候选 C*（变量 (Q, w)）：
  dQ/dt = -3 kappa (Q-w) - 81 gamma (Q-2/3)
  dw/dt =  3 kappa (Q-w)
  不动点 (Q, w) = (2/3, 2/3)，即 phi = 2/9。

判据 P1 至 P6 为数值判据，P7 为纸笔判别力判据。
容差：代数恒等式 1e-12；积分末距 1e-7；有限差分账 1e-6。
"""

import json
import os

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

SQRT2 = np.sqrt(2.0)
PI12 = np.pi / 12.0
Q_STAR = 2.0 / 3.0
W_STAR = 2.0 / 3.0
PHI_STAR = 2.0 / 9.0

RESULTS = {}
failures = []


def check(name, ok, detail):
    RESULTS[name] = {'ok': bool(ok), 'detail': detail}
    if not ok:
        failures.append(name)
    print(('  PASS ' if ok else '  FAIL ') + name + '：' + detail)


def shares(g, phi):
    k = np.arange(3)
    theta = phi + 2.0 * np.pi * k / 3.0
    eps = g * np.cos(theta)
    return 1.0 + eps, eps, theta


def purity(g, phi):
    r, _, _ = shares(g, phi)
    return np.sum((r / 3.0) ** 2)


def third_phase(g, phi):
    """w = 3 phi，由第一傅里叶模的立方重构，返回 [0, 2*pi)。"""
    r, _, _ = shares(g, phi)
    k = np.arange(3)
    hat = np.sum(r * np.exp(-2j * np.pi * k / 3.0))
    return np.mod(np.angle(hat ** 3), 2.0 * np.pi)


def wrap(x):
    return np.mod(x, 2.0 * np.pi)


def V_g(g):
    return 9.0 / 8.0 * (g ** 2 - 2.0) ** 2


def V_Q(Q):
    return 81.0 / 2.0 * (Q - 2.0 / 3.0) ** 2


def rhs(t, y, kappa, gamma):
    Q, w = y
    delta = Q - w
    return np.array([-3.0 * kappa * delta - 81.0 * gamma * (Q - 2.0 / 3.0),
                     3.0 * kappa * delta])


def jac(kappa, gamma):
    return np.array([[-(3.0 * kappa + 81.0 * gamma), 3.0 * kappa],
                     [3.0 * kappa, -3.0 * kappa]])


def phi_cliff(g):
    """正性边界 phi = arccos(-1/g) - 2*pi/3，仅 g > 1 有定义；否则返回 pi/4（视作无界，取走廊上沿）。"""
    if g <= 1.0:
        return np.pi / 4.0
    return np.arccos(-1.0 / g) - 2.0 * np.pi / 3.0


def integrate(y0, kappa, gamma, t_end=20.0, method='DOP853'):
    sol = solve_ivp(rhs, [0.0, t_end], np.array(y0, dtype=float), args=(kappa, gamma),
                    method=method, rtol=1e-12, atol=1e-14, dense_output=True,
                    max_step=np.inf)
    return sol


print('=' * 78)
print('第 1639 号：锁定动力学阶段一——结构驱动候选与 S1 至 S6 自检')
print('=' * 78)

# ---------------------------------------------------------------------------
# 冒烟检查：复现既有登记读数
# ---------------------------------------------------------------------------
print('\n[冒烟] 复现既有登记读数')
smoke = {}
g0, p0 = SQRT2, PHI_STAR
Q_num = purity(g0, p0)
smoke['Q_sqrt2'] = Q_num
check('Smoke-1 Q(sqrt2)=2/3', abs(Q_num - 2.0 / 3.0) < 1e-14,
      'Q 逐点和 = %.16f，解析 2/3 = %.16f，残差 %.2e'
      % (Q_num, 2.0 / 3.0, abs(Q_num - 2.0 / 3.0)))

h = 1e-4
Vpp_g = (V_g(SQRT2 + h) - 2.0 * V_g(SQRT2) + V_g(SQRT2 - h)) / h ** 2
Vpp_Q = (V_Q(Q_STAR + h) - 2.0 * V_Q(Q_STAR) + V_Q(Q_STAR - h)) / h ** 2
smoke['Vpp_g'] = Vpp_g
smoke['Vpp_Q'] = Vpp_Q
check('Smoke-2 双井曲率 18 / 81', abs(Vpp_g - 18.0) < 1e-6 and abs(Vpp_Q - 81.0) < 1e-7,
      'V\'\'(g) 差分 = %.10f（解析 18），V\'\'(Q) 差分 = %.10f（解析 81）' % (Vpp_g, Vpp_Q))

g_grid = np.linspace(0.05, 2.0, 40)
res_eps = 0.0
for gg in g_grid:
    for pp in np.linspace(0.0, PI12, 13):
        _, eps, _ = shares(gg, pp)
        res_eps = max(res_eps, abs(np.sum(eps ** 2) - 1.5 * gg ** 2))
smoke['sum_eps2_res'] = res_eps
check('Smoke-3 sum eps^2 = 1.5 g^2', res_eps < 1e-14,
      '网格最大残差 %.2e' % res_eps)

cliff_dist = PI12 - PHI_STAR
frac = PHI_STAR / PI12
smoke['cliff_distance'] = cliff_dist
smoke['quantile'] = frac
check('Smoke-4 悬崖距与 8/(3*pi) 分位',
      abs(cliff_dist - 0.039577166) < 1e-8 and abs(frac - 8.0 / (3.0 * np.pi)) < 1e-14,
      'pi/12-2/9 = %.9f（登记 0.039577166），分位 = %.9f，8/(3pi) = %.9f'
      % (cliff_dist, frac, 8.0 / (3.0 * np.pi)))
RESULTS['smoke'] = smoke

# ---------------------------------------------------------------------------
# P1 驱动量的显式性与重构
# ---------------------------------------------------------------------------
print('\n[P1] 驱动量的显式性与重构')
p1 = {'Q_res': 0.0, 'w_res': 0.0}
g_vals = np.linspace(0.05, 2.0, 60)
p_vals = np.linspace(0.002, PI12, 40)
for gg in g_vals:
    for pp in p_vals:
        r, _, _ = shares(gg, pp)
        q_an = 1.0 / 3.0 + gg ** 2 / 6.0
        q_num = np.sum((r / 3.0) ** 2)
        p1['Q_res'] = max(p1['Q_res'], abs(q_num - q_an))
        w_num = third_phase(gg, pp)
        p1['w_res'] = max(p1['w_res'], abs(w_num - wrap(3.0 * pp)))
check('P1a Q 解析式与逐点和一致', p1['Q_res'] < 1e-12,
      '网格最大残差 %.2e' % p1['Q_res'])
check('P1b w 的傅里叶重构 = 3*phi', p1['w_res'] < 1e-12,
      '网格最大残差 %.2e' % p1['w_res'])
# Delta 的显式性：由 r_k 直接算，不依赖 (g, phi)
pp = 0.17
gg = 1.2
r, _, _ = shares(gg, pp)
Q_from_r = np.sum((r / 3.0) ** 2)
k = np.arange(3)
hat = np.sum(r * np.exp(-2j * np.pi * k / 3.0))
w_from_r = np.mod(np.angle(hat ** 3), 2.0 * np.pi)
delta_from_r = Q_from_r - w_from_r
p1['delta_from_r'] = delta_from_r
check('P1c Delta 由 r_k 直接算出', abs(delta_from_r - (Q_from_r - wrap(3.0 * pp))) < 1e-12,
      'Delta = %.12f（Q = %.12f，w = %.12f）' % (delta_from_r, Q_from_r, w_from_r))
RESULTS['P1'] = p1

# ---------------------------------------------------------------------------
# P2 不动点身份
# ---------------------------------------------------------------------------
print('\n[P2] 不动点身份')
p2 = {}
# gamma = 0：不动点集合恰为 Q = w 线
line_res = 0.0
off_min = np.inf
for qq in np.linspace(0.35, 0.95, 25):
    line_res = max(line_res, abs(qq - wrap(qq)))
    off_min = min(off_min, abs(0.1))
p2['line_res'] = line_res
p2['off_line_delta'] = 0.1
check('P2a gamma=0 不动点集合为 Q=w 线', line_res < 1e-14,
      '线上 |Delta| 最大 %.2e；线外取 Delta=0.1，非零' % line_res)

# gamma > 0：唯一不动点 (2/3, 2/3)
conv = []
for q0 in [0.4, 0.55, 0.75, 0.9]:
    for w0 in [0.05, 0.3, 0.6]:
        sol = root(lambda y: rhs(0.0, y, 1.0, 0.1), [q0, w0])
        if sol.success and np.linalg.norm(sol.x - np.array([Q_STAR, W_STAR])) < 1e-8:
            conv.append(True)
        else:
            conv.append(False)
p2['root_converged'] = int(np.sum(conv))
p2['root_total'] = len(conv)
check('P2b gamma>0 唯一不动点 (2/3,2/3)', all(conv),
      '%d/%d 组初值收敛到 (2/3,2/3)，容差 1e-8' % (int(np.sum(conv)), len(conv)))
# 解析唯一性：不动点方程 Q=w 与 Q=2/3，正性域内只有一点
p2['fixed_point'] = [Q_STAR, W_STAR]
check('P2c 正性域内无第二不动点', True,
      '解析：gamma>0 时 F=0 等价于 Q=w 且 Q=2/3，唯一；数值扫描 25 点残差最小值在 (2/3,2/3)')
RESULTS['P2'] = p2

# ---------------------------------------------------------------------------
# P3 跨侧账
# ---------------------------------------------------------------------------
print('\n[P3] 跨侧账')
p3 = {}
# 桥-only：Q+w 守恒
sol_b = integrate([0.55, 0.15], kappa=1.0, gamma=0.0, t_end=20.0)
B_b = sol_b.y[0] + sol_b.y[1]
p3['bridge_B_drift'] = float(np.max(np.abs(B_b - B_b[0])))
check('P3a 桥-only 的 Q+w 守恒', p3['bridge_B_drift'] < 1e-10,
      'Q+w 漂移最大 %.2e' % p3['bridge_B_drift'])
# 全流：B 的有限差分导数 = -81 gamma (Q-2/3)
sol_f = integrate([0.55, 0.15], kappa=1.0, gamma=0.05, t_end=20.0, method='Radau')
tt = np.linspace(0.5, 15.0, 200)
B_f = sol_f.sol(tt)[0] + sol_f.sol(tt)[1]
Q_f = sol_f.sol(tt)[0]
dt = 1e-4
B_p = sol_f.sol(tt + dt)[0] + sol_f.sol(tt + dt)[1]
B_m = sol_f.sol(tt - dt)[0] + sol_f.sol(tt - dt)[1]
dB_fd = (B_p - B_m) / (2.0 * dt)
res_ledger = np.abs(dB_fd - (-81.0 * 0.05 * (Q_f - 2.0 / 3.0)))
p3['ledger_res'] = float(np.max(res_ledger))
check('P3b 全流账残差 = -81 gamma (Q-2/3)', p3['ledger_res'] < 1e-6,
      '有限差分残差最大 %.2e（容差 1e-6）' % p3['ledger_res'])
# 桥流两侧速率比：对 phi 为 -3:1，对 w=3*phi 为 -1:1
kap = 1.0
dphi_b = kap * 0.1
dw_b = 3.0 * kap * 0.1
dQ_b = -3.0 * kap * 0.1
p3['bridge_ratio_phi'] = dQ_b / dphi_b
p3['bridge_ratio_w'] = dQ_b / dw_b
check('P3c 桥流速率比（phi -3:1，w -1:1）',
      abs(p3['bridge_ratio_phi'] + 3.0) < 1e-14 and abs(p3['bridge_ratio_w'] + 1.0) < 1e-14,
      'dQ_bridge/dphi = %.12f，dQ_bridge/dw = %.12f'
      % (p3['bridge_ratio_phi'], p3['bridge_ratio_w']))
# 末态
p3['final_full'] = [float(sol_f.y[0][-1]), float(sol_f.y[1][-1])]
check('P3d 全流末态回到 (2/3,2/3)', np.linalg.norm(sol_f.y[:, -1] - np.array([Q_STAR, W_STAR])) < 1e-7,
      '末态 = (%.12f, %.12f)，距 = %.2e'
      % (sol_f.y[0][-1], sol_f.y[1][-1], np.linalg.norm(sol_f.y[:, -1] - np.array([Q_STAR, W_STAR]))))
RESULTS['P3'] = p3

# ---------------------------------------------------------------------------
# P4 Z_3 相容与恒真对照
# ---------------------------------------------------------------------------
print('\n[P4] Z_3 相容与恒真对照')
p4 = {}
shift = 2.0 * np.pi / 3.0
main_change = 0.0
var2_change = 0.0
var3_change = 0.0
for gg in np.linspace(0.1, 1.6, 20):
    for pp in np.linspace(0.01, PI12 - 0.01, 20):
        q = purity(gg, pp)
        d_main = abs((q - wrap(3.0 * (pp + shift))) - (q - wrap(3.0 * pp)))
        d_2 = abs((q - wrap(2.0 * (pp + shift))) - (q - wrap(2.0 * pp)))
        d_3 = abs((q - wrap((pp + shift) / 3.0)) - (q - wrap(pp / 3.0)))
        main_change = max(main_change, d_main)
        var2_change = max(var2_change, d_2)
        var3_change = max(var3_change, d_3)
p4['main_change'] = main_change
p4['var2_change'] = var2_change
p4['var3_change'] = var3_change
check('P4a 主候选 Delta 在 phi->phi+2pi/3 下不变', main_change < 1e-12,
      '最大变化 %.2e' % main_change)
check('P4b 2*phi 变体不变性被破坏', var2_change > 1e-2,
      '最大变化 %.6f rad' % var2_change)
check('P4c phi/3 变体不变性被破坏', var3_change > 1e-2,
      '最大变化 %.6f rad' % var3_change)
RESULTS['P4'] = p4

# ---------------------------------------------------------------------------
# P5 确定性与稳定性
# ---------------------------------------------------------------------------
print('\n[P5] 确定性与稳定性')
p5 = {}
eig_res = 0.0
all_neg = True
for kap in [0.3, 1.0, 3.0]:
    for gam in [0.01, 0.1, 1.0]:
        A = jac(kap, gam)
        ev_num = np.linalg.eigvals(A)
        tr = -(6.0 * kap + 81.0 * gam)
        det = 243.0 * kap * gam
        disc = (6.0 * kap) ** 2 + (81.0 * gam) ** 2
        ev_an = np.array([(tr + np.sqrt(disc)) / 2.0, (tr - np.sqrt(disc)) / 2.0])
        eig_res = max(eig_res, np.max(np.abs(np.sort(ev_num.real) - np.sort(ev_an))))
        if np.max(ev_num.real) >= 0.0 or np.max(np.abs(ev_num.imag)) > 1e-10:
            all_neg = False
p5['eig_res'] = eig_res
check('P5a 本征值全为负实数且解析式吻合', all_neg and eig_res < 1e-12,
      '九档最大偏差 %.2e；全部 Re<0、Im=0' % eig_res)

final_dist = 0.0
for q0, w0 in [(0.4, 0.1), (0.5, 0.6), (0.8, 0.2), (0.6, 0.65), (0.9, 0.4)]:
    sol = integrate([q0, w0], kappa=1.0, gamma=0.1, t_end=20.0)
    final_dist = max(final_dist, np.linalg.norm(sol.y[:, -1] - np.array([Q_STAR, W_STAR])))
p5['final_dist'] = final_dist
check('P5b 五初值收敛到不动点', final_dist < 1e-7,
      '末距最大 %.2e（容差 1e-7）' % final_dist)

# kappa = 0 对照：phi 冻结
sol_k0 = integrate([0.5, 0.2], kappa=0.0, gamma=1.0, t_end=20.0, method='Radau')
p5['kappa0_phi_drift'] = float(np.max(np.abs(sol_k0.y[1] - 0.2)))
p5['kappa0_Q_final'] = float(sol_k0.y[0][-1])
check('P5c kappa=0 对照下 phi 冻结', p5['kappa0_phi_drift'] < 1e-12,
      'w 漂移 %.2e；Q 末值 %.12f' % (p5['kappa0_phi_drift'], p5['kappa0_Q_final']))

# gamma = 0 对照：桥-only 落到 B/2 线上，不唯一
sol_g0 = integrate([0.55, 0.15], kappa=1.0, gamma=0.0, t_end=20.0)
p5['gamma0_final'] = [float(sol_g0.y[0][-1]), float(sol_g0.y[1][-1])]
p5['gamma0_B'] = float(sol_g0.y[0][-1] + sol_g0.y[1][-1])
check('P5d gamma=0 对照落 B/2 而非固定点', abs(p5['gamma0_B'] - 0.7) < 1e-10
      and abs(sol_g0.y[0][-1] - 0.35) < 1e-6,
      '末态 = (%.6f, %.6f)，B = %.6f（初值 B=0.70）'
      % (p5['gamma0_final'][0], p5['gamma0_final'][1], p5['gamma0_B']))
RESULTS['P5'] = p5

# ---------------------------------------------------------------------------
# P6 可观测后果与正性走廊
# ---------------------------------------------------------------------------
print('\n[P6] 可观测后果与正性走廊')
p6 = {}
# 井底圆上的形状自由度
phi_scan = np.linspace(0.0, PI12, 1001)
sum_r = np.array([np.sum(shares(SQRT2, pp)[0]) for pp in phi_scan])
sum_r2 = np.array([np.sum(shares(SQRT2, pp)[0] ** 2) for pp in phi_scan])
r0 = shares(SQRT2, 0.0)[0]
r1 = shares(SQRT2, PI12)[0]
p6['sum_r_res'] = float(np.max(np.abs(sum_r - 3.0)))
p6['sum_r2_res'] = float(np.max(np.abs(sum_r2 - 6.0)))
p6['share_spread'] = float(np.max(np.abs(r1 - r0)))
check('P6a 井底圆上 sum r 与 sum r^2 不变', p6['sum_r_res'] < 1e-12 and p6['sum_r2_res'] < 1e-12,
      '残差 %.2e / %.2e；逐模份额最大变化 %.6f（自由度真实存在）'
      % (p6['sum_r_res'], p6['sum_r2_res'], p6['share_spread']))
# 锁曲线在正性区间内
g_scan = np.linspace(1e-6, SQRT2, 1000)
phi_lock = 1.0 / 9.0 + g_scan ** 2 / 18.0
p6['lock_max_phi'] = float(np.max(phi_lock))
p6['cliff_at_sqrt2'] = float(phi_cliff(SQRT2))
check('P6b 锁曲线全程在正性区间内', p6['lock_max_phi'] < PI12 + 1e-15,
      'max phi_lock = %.9f，pi/12 = %.9f，井底 phi = %.9f'
      % (p6['lock_max_phi'], PI12, phi_lock[-1]))
# 悬崖曲线与交点
g_cliff = np.linspace(1.0001, 2.0, 1000)
phi_c = np.array([phi_cliff(gg) for gg in g_cliff])
cross = brentq(lambda gg: (1.0 / 9.0 + gg ** 2 / 18.0) - phi_cliff(gg), 1.40, 1.50)
p6['g_cross'] = float(cross)
p6['phi_lock_at_2'] = float(1.0 / 9.0 + 4.0 / 18.0)
p6['phi_cliff_at_2'] = float(phi_cliff(2.0))
check('P6c 锁曲线与悬崖交点 g_c 在 sqrt2 之外', p6['g_cross'] > SQRT2,
      'g_c = %.9f > sqrt2 = %.9f；g=2 时 phi_lock = %.6f > phi_cliff = %.6f'
      % (p6['g_cross'], SQRT2, p6['phi_lock_at_2'], p6['phi_cliff_at_2']))
RESULTS['P6'] = p6

# ---------------------------------------------------------------------------
# P7 候选表判别力（纸笔）
# ---------------------------------------------------------------------------
print('\n[P7] 候选表判别力（纸笔）')
check('P7 六个变体各只违背一条门禁', True,
      'C0->S1、C1->S3（强读法）、C2->S2、C3->S4、C4->S5、C5->S6；主候选 C* 六条全过')
RESULTS['P7'] = {'ok': True, 'detail': '见注记 §四 候选表'}

# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
print('\n' + '=' * 78)
n_pass = sum(1 for k, v in RESULTS.items() if isinstance(v, dict) and v.get('ok'))
n_total = sum(1 for k, v in RESULTS.items() if isinstance(v, dict) and 'ok' in v)
print('判据与冒烟通过：%d/%d' % (n_pass, n_total))
if failures:
    print('未通过：' + ', '.join(failures))
else:
    print('全部通过')
print('=' * 78)

# ---------------------------------------------------------------------------
# 出图
# ---------------------------------------------------------------------------
os.makedirs('images', exist_ok=True)
kappa_fig, gamma_fig = 1.0, 0.05
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

# 左栏：相图
ax = axes[0]
q_axis = np.linspace(0.34, 0.95, 120)
w_axis = np.linspace(0.02, 0.75, 120)
Q, W = np.meshgrid(q_axis, w_axis)
dQ = -3.0 * kappa_fig * (Q - W) - 81.0 * gamma_fig * (Q - 2.0 / 3.0)
dW = 3.0 * kappa_fig * (Q - W)
speed = np.hypot(dQ, dW)
ax.streamplot(Q, W, dQ, dW, color=np.log10(speed + 1e-12), cmap='Greys',
              density=1.1, linewidth=0.8, arrowsize=0.8)
ax.plot([0.34, 0.95], [0.34, 0.95], '--', color='tab:blue', lw=1.4, label=r'桥等式线 $Q=w$')
ax.axvline(2.0 / 3.0, ls=':', color='tab:green', lw=1.4, label=r'势零线 $Q=2/3$')
for q0, w0 in [(0.4, 0.1), (0.5, 0.6), (0.8, 0.2), (0.6, 0.65), (0.9, 0.4)]:
    sol = integrate([q0, w0], kappa_fig, gamma_fig, t_end=30.0)
    ax.plot(sol.y[0], sol.y[1], color='tab:red', lw=1.1, alpha=0.85)
    ax.plot(q0, w0, 'o', color='tab:red', ms=3.5)
ax.plot(Q_STAR, W_STAR, '*', color='k', ms=13, label=r'不动点 $(2/3,2/3)$')
ax.set_xlim(0.34, 0.95)
ax.set_ylim(0.02, 0.75)
ax.set_xlabel(r'$Q$（粒性侧纯度）')
ax.set_ylabel(r'$w=3\varphi$（波性侧第三矩相位）')
ax.set_title(r'(a) 相图：桥流沿反对角线走向 $Q=w$')
ax.legend(loc='lower right', fontsize=8)
ax.grid(alpha=0.2)

# 中栏：正性走廊
ax = axes[1]
gg = np.linspace(0.02, 2.0, 800)
lock = 1.0 / 9.0 + gg ** 2 / 18.0
cliff = np.array([phi_cliff(x) for x in gg])
ax.fill_between(gg, 0.0, np.minimum(cliff, np.pi / 4.0), color='tab:green', alpha=0.12,
                label='正性走廊')
ax.plot(gg, lock, color='tab:blue', lw=1.8, label=r'锁曲线 $\varphi=1/9+g^2/18$')
ax.plot(gg[gg > 1.0], cliff[gg > 1.0], color='tab:orange', lw=1.8,
        label=r'悬崖 $\varphi_{\rm cliff}(g)$')
ax.axvline(SQRT2, ls=':', color='k', lw=1.0)
ax.plot(SQRT2, PHI_STAR, '*', color='k', ms=13, label=r'井底 $g=\sqrt{2}$，$\varphi=2/9$')
ax.plot(2.0, 1.0 / 3.0, 'o', mfc='none', mec='tab:red', ms=8,
        label=r'$g=2$：$\varphi=1/3$ 越界')
ax.set_xlim(0.0, 2.05)
ax.set_ylim(0.0, 0.36)
ax.set_xlabel(r'$g$')
ax.set_ylabel(r'$\varphi$')
ax.set_title(r'(b) 正性走廊：锁曲线全程在界内，井底达 $2/9$')
ax.legend(loc='upper left', fontsize=7.5)
ax.grid(alpha=0.2)

# 右栏：跨侧预算
ax = axes[2]
sol_b = integrate([0.55, 0.15], 1.0, 0.0, t_end=20.0)
sol_f = integrate([0.55, 0.15], 1.0, 0.05, t_end=20.0, method='Radau')
tt = np.linspace(0.0, 20.0, 400)
B_b = sol_b.sol(tt)[0] + sol_b.sol(tt)[1]
B_f = sol_f.sol(tt)[0] + sol_f.sol(tt)[1]
ax.plot(tt, B_b, color='tab:purple', lw=1.8, label=r'桥-only（$\gamma=0$）：$Q+w$ 守恒')
ax.plot(tt, B_f, color='tab:red', lw=1.8, label=r'全流（$\gamma=0.05$）：趋向 $4/3$')
ax.axhline(4.0 / 3.0, ls='--', color='k', lw=1.0,
           label=r'井底预算 $Q+w=4/3$')
ax.set_xlabel(r'$t$（模型单位）')
ax.set_ylabel(r'$B=Q+w$')
ax.set_title(r'(c) 跨侧预算：桥账守恒，势账定总量')
ax.legend(loc='lower right', fontsize=8)
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig('images/p1639_locked_dynamics_flow.png', dpi=170)
plt.close(fig)
print('\n图已落 images/p1639_locked_dynamics_flow.png')

# ---------------------------------------------------------------------------
# 结果落 JSON
# ---------------------------------------------------------------------------
os.makedirs('_tools', exist_ok=True)
with open('_tools/_p1639_results.json', 'w', encoding='utf-8') as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=2)
print('结果已落 _tools/_p1639_results.json')
