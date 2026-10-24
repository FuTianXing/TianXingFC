# -*- coding: utf-8 -*-
r"""
restored_tension_reconciliation.py

[壁张力对表的装配复原重做轮] 第 818 号（判据 RR-1 至 RR-5）

第 599 号 R1 判否的回源结论与重做。第 599 号的「甲装配（第 341 条同构）」
实为 E = (1/2)Sum(dv)^2 + 2K Sum(1-cos 2πv)（每站点 2K），而第 341 条原文
装配（largeK_wall_closed_form.py 的 energy()）是每站点 K：反推时把尾闭式
sigma_tail 中「两个中间站点合计」的 2K(1-cos 2πε) 误读为单站点系数。
读数佐证：反推装配 K=0.1 档全局极小 0.4053 恰为第 341 条表 K=0.2 档值
0.405285；且第 599 号沿用的 eps_star 种子方程 eps*(3-exp(-kappa)) +
2πK sin 2πeps = 1 本身就是 K 口径，反推装配连自身的种子方程都不满足。

本轮装置（AST 逐字摘取源脚本函数，不重造实现，方法同第 735 号）：
  甲复原装配（rest）：第 341 条原文几何——开链 N=257、固定端 u_0=0、
    u_{N-1}=1、每站点 K(1-cos 2πu)（摘自 largeK_wall_closed_form.py：
    energy/grad_int/sigma_1d）。
  甲复原 wrap 几何（rest-wrap）：第 599 号 wrap 链几何（N=256、Q=1）但
    势系数改回每站点 K（本轮本地实现，梯度经数值差分核对）。
  甲反推装配（rev）：第 599 号原实现（每站点 2K、wrap 链），作归因对照。
  乙装配（B）：第 599 号原实现（三分量 FK 扣 Q=(1,0,0)），逐位保持原协议。

判据（先立理论期望再实现；对象类型前置：RR-1/RR-2 为参数-构型复合判据，
RR-3/RR-4/RR-5 为构型判据）

RR-1（装配复原判定）：甲复原 K=0.1/0.2/0.3 档对第 341 条表值
  0.345133/0.405285/0.431444 相对偏差 <= 1e-5（表值 6 位小数舍入半宽
  5e-7 相对 ~1.5e-6 + L-BFGS-B 收敛），K=1.0 档对尾闭式 sigma_tail
  相对偏差 <= 1e-6；wrap 几何复原装配全局极小对开链 sigma_1D 相对偏差
  <= 5e-3（几何差预算 O(sigma/N) ~ 0.2%）。期望 PASS。
  恒真防护：反推装配在同判据下 FAIL（第 599 号实测偏差 7.2% 至 17.4%）。
RR-2（因子 2 归因判定）：sigma_rev(K) 对 sigma_1D(2K)（复原装置在 2K 档）
  K=0.1/0.2/0.3/1.0 逐档相对偏差 <= 5e-3。期望 PASS：因子 2 是反推装配
  与复原装配的唯一实质差异，R1 判否完全归因于势项系数误读。
RR-3（复原对表判定）：K=0.1/0.2/0.3/1.0 档 Delta(K) = sigma_1D(K) -
  E_乙(K) 全档 > 0（乙位错仍比复原壁张力便宜）；乙 K=1 基线逐位复现
  第 598/599 条 0.329019（相对 < 1e-5）；嵌入结构不等式重新表述为
  E_乙(K) <= sigma_1D(2K) 并逐档核验（有嵌入保证的一侧）。
RR-4（机制分解更新）：K=1 档甲复原极小分解键 + 势，势比 = 势_乙/势_甲、
  键比 = 键_乙/键_甲；判据：势比 < 1 且 键比 < 1（delta 整数化压势与
  跟随摊薄压键两机制方向保持），并给更新数值（旧条件值 0.114 与 0.734）。
RR-5（快跳支持有性判定）：复原 wrap 装配中 K=0.1/0.2/0.3/1.0 档，从第
  341 条 §四 指数尾剖面（eps* 平衡值 + cosh kappa 尾）构造的种子出发弛豫
  终态 = 该几何全局极小（相对差 <= 1e-8），快跳支极小在复原装配中存在；
  对照：两格种子（eps, 1-eps, 0）含隐含反壁（回程 1-eps -> 0 的下跳），
  K >= 0.3 档困于壁-反壁对定态、不到达全局极小，本判据非恒真。该反壁
  机制同时澄清第 599 号 R1b 诊断「快跳种子滑走」的形态。

自检（冒烟）
SC-1 梯度核对：复原 wrap 装配解析梯度对数值差分，随机场最大偏差 < 1e-8。
SC-2 移植基线：sigma_rev K=0.1/0.2/0.3 复现第 599 号实测 0.4053/0.4462/
  0.4623（相对 < 1e-3）。
SC-3 尾闭式协议核对：sigma_tail(0.15) 与 sigma_1D(0.15) 相对差 < 1e-7
  （第 341 条 Z9：该档逐位重合）。
SC-4 链长收敛：K=0.3 档 N=257 对 N=513 链长差 < 1e-9。

可逆性：判据敏感（两装配、K 网格、破对称扰动、弛豫协议绑定，同第 599 号）。
运行：python 验证脚本/restored_tension_reconciliation.py
"""
import ast
import math
import time

import numpy as np
from scipy.optimize import minimize, brentq

T_START = time.time()
TWO_PI = 2.0 * math.pi
ROOT = r'D:\software\TianXingFC\验证脚本'
FIG = r'D:\software\TianXingFC\images\p818_restored_tension.png'

print('=' * 76)
print('壁张力对表的装配复原重做轮（第 818 号，判据 RR-1 至 RR-5）')
print('=' * 76)
print('第 599 号 R1 判否归因：反推装配势项系数每站点 2K，第 341 条原文为每')
print('站点 K（尾闭式两站点合计 2K 误读为单站点系数）；本轮复原后重对表。')
print()


def extract_funcs(path, extra, names):
    """AST 逐字摘取源脚本的函数与标量赋值（方法同第 735 号）。"""
    src = open(path, encoding='utf-8').read()
    tree = ast.parse(src)
    ns = dict(extra)
    got = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            seg = ast.get_source_segment(src, node)
            exec(compile(seg, path, 'exec'), ns)
            got.append(node.name)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            nm = node.targets[0].id
            if nm in names:
                exec(compile(ast.get_source_segment(src, node), path, 'exec'), ns)
                got.append(nm)
    missing = set(names) - set(got)
    assert not missing, 'AST 摘取缺项：%r' % missing
    return ns


# ---- 甲复原装置：第 341 条原文（开链 N=257、每站点 K、L-BFGS-B）----
d341 = extract_funcs(
    ROOT + r'\largeK_wall_closed_form.py',
    {'np': np, 'minimize': minimize, 'brentq': brentq, 'math': math},
    ['N', 'CX', 'energy', 'grad_int', 'sigma_1d'])
N341 = d341['N']
sigma_1d = d341['sigma_1d']
energy_341 = d341['energy']

# ---- 甲反推装置与乙装置：第 599 号原实现（每站点 2K、wrap 链；FK 三分量）----
d599 = extract_funcs(
    ROOT + r'\tension_reconciliation.py',
    {'np': np, 'math': math},
    ['N', 'TWO_PI', 'NSTEPS', 'PAIRS', 'Q_BETA', 'chain_dvQ', 'energy_A',
     'grad_A', 'energy_B', 'grad_B', 'decompose_B', 'relax_A', 'relax_B',
     'init_wall', 'break_sym', 'two_seed', 'eps_star', 'sigma_global',
     'init_beta'])
N599 = d599['N']
sigma_global_rev = d599['sigma_global']
energy_B = d599['energy_B']
relax_B = d599['relax_B']
decompose_B = d599['decompose_B']
init_beta = d599['init_beta']
init_wall = d599['init_wall']
break_sym = d599['break_sym']
two_seed = d599['two_seed']
eps_star = d599['eps_star']
chain_dvQ = d599['chain_dvQ']
relax_A_rev = d599['relax_A']
energy_A_rev = d599['energy_A']

REF_341 = {0.1: 0.345133, 0.2: 0.405285, 0.3: 0.431444}
REF_REV_599 = {0.1: 0.4053, 0.2: 0.4462, 0.3: 0.4623}
KS = [0.1, 0.2, 0.3, 1.0]


def sigma_tail(K):
    """第 341 条尾闭式（K 口径，与一维精确极小在 K>=0.1 档逐位重合）：
    cosh kappa = 1 + 2 pi^2 K，t = tanh(kappa/2)，s = exp(-kappa)，
    eps*(3 - s) + 2 pi K sin 2 pi eps = 1，
    sigma_tail = 1/2[2 eps^2 t + (1-2 eps)^2] + 2K(1-cos 2 pi eps)
                 + 2K sum_{j>=1}[1 - cos(2 pi eps s^j)]。"""
    kap = math.acosh(1.0 + 2.0 * math.pi ** 2 * K)
    t = math.tanh(kap / 2.0)
    s = math.exp(-kap)
    c = 3.0 - s
    lo, hi = 1e-8, 0.5
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if mid * c + 2.0 * math.pi * K * math.sin(TWO_PI * mid) > 1.0:
            hi = mid
        else:
            lo = mid
    e = 0.5 * (lo + hi)
    tail = 0.0
    ek = s
    for _ in range(400):
        term = 1.0 - math.cos(TWO_PI * e * ek)
        tail += term
        if term < 1e-20:
            break
        ek *= s
    return (0.5 * (2.0 * e * e * t + (1.0 - 2.0 * e) ** 2)
            + 2.0 * K * (1.0 - math.cos(TWO_PI * e))
            + 2.0 * K * tail)


# ---- 复原 wrap 几何（第 599 号几何、每站点 K）----
def energy_A_rest(v, K, Q=1):
    dv = chain_dvQ(v, Q)
    return 0.5 * float(np.sum(dv ** 2)) + K * float(np.sum(1.0 - np.cos(TWO_PI * v)))


def grad_A_rest(v, K, Q=1):
    dv = chain_dvQ(v, Q)
    return (np.roll(dv, 1) - dv) + 2.0 * math.pi * K * np.sin(TWO_PI * v)


def relax_rest(v0, K, nsteps=None):
    nsteps = nsteps or d599['NSTEPS']
    v = v0.copy()
    eta = min(0.01, 0.3 / (4.0 + 8.0 * math.pi ** 2 * K))
    for step in range(nsteps):
        v = v - eta * grad_A_rest(v, K)
        if step % 10000 == 9999:
            gv = grad_A_rest(v, K)
            if float(np.max(np.abs(gv))) < 1e-10:
                return v, energy_A_rest(v, K), True
    return v, energy_A_rest(v, K), False


def sigma_global_rest(K):
    """复原 wrap 几何全局极小：eps* 平衡种子（K 口径，现与本装配一致）
    与破对称光滑种子取最低。"""
    best = None
    for sd in [two_seed(N599, eps_star(K)),
               break_sym(init_wall(N599, 2.0)), break_sym(init_wall(N599, 8.0))]:
        _, e, _ = relax_rest(sd, K)
        if best is None or e < best[1]:
            best = (sd, e)
    return best[1]


# ---------- SC-1 梯度核对 ----------
print('--- SC-1 复原 wrap 装配梯度核对（解析 对 数值差分，随机场 10 例）---')
rng = np.random.default_rng(20261024)
dev_g = 0.0
h = 1e-5
for _ in range(10):
    v_t = rng.normal(0.3, 0.25, N599)
    v_t = v_t - np.floor(v_t)
    g_an = grad_A_rest(v_t, 0.7)
    g_num = np.empty_like(v_t)
    for i in range(N599):
        vp = v_t.copy(); vp[i] += h
        vm = v_t.copy(); vm[i] -= h
        g_num[i] = (energy_A_rest(vp, 0.7) - energy_A_rest(vm, 0.7)) / (2 * h)
    dev_g = max(dev_g, float(np.max(np.abs(g_an - g_num))))
print('   h = %g（舍入 eps*E/h ~ 2e-16*90/1e-5 = 2e-9，截断 h^2*f\'\'\'/6 ~ 1.5e-9，'
      '都在 1e-8 容差内）' % h)
print('   max |grad_analytic - grad_numeric| = %.2e（判据 < 1e-8）' % dev_g)
sc1_ok = dev_g < 1e-8
print('   [%s] SC-1' % ('PASS' if sc1_ok else 'FAIL'))

# ---------- SC-2 移植基线：反推装配复现第 599 号实测 ----------
print('--- SC-2 sigma_rev 复现第 599 号实测（0.4053/0.4462/0.4623）---')
sc2_ok = True
sig_rev = {}
for K in [0.1, 0.2, 0.3]:
    e = sigma_global_rev(K)
    sig_rev[K] = e
    dev = abs(e - REF_REV_599[K]) / REF_REV_599[K]
    print('   K = %-4g：sigma_rev = %.6f（第 599 号 %.4f，相对 %.2e）'
          % (K, e, REF_REV_599[K], dev))
    if dev > 1e-3:
        sc2_ok = False
print('   [%s] SC-2' % ('PASS' if sc2_ok else 'FAIL'))

# ---------- SC-3 尾闭式协议核对 ----------
print('--- SC-3 sigma_tail(0.15) 对 sigma_1D(0.15)（第 341 条 Z9 档）---')
e_15, _, _ = sigma_1d(0.15)
dev_tail = abs(sigma_tail(0.15) - e_15) / e_15
print('   sigma_tail = %.10f，sigma_1D = %.10f，相对 %.2e（判据 < 1e-7）'
      % (sigma_tail(0.15), e_15, dev_tail))
sc3_ok = dev_tail < 1e-7
print('   [%s] SC-3' % ('PASS' if sc3_ok else 'FAIL'))

# ---------- SC-4 链长收敛 ----------
print('--- SC-4 K=0.3 档 N=257 对 N=513 链长差 ---')
e_257, _, _ = sigma_1d(0.3)
e_513, _, _ = sigma_1d(0.3, n=513)
dev_len = abs(e_257 - e_513)
print('   差 = %.2e（判据 < 1e-9）' % dev_len)
sc4_ok = dev_len < 1e-9
print('   [%s] SC-4' % ('PASS' if sc4_ok else 'FAIL'))
print()

# ---------- RR-1 装配复原判定 ----------
print('--- RR-1 装配复原（开链 sigma_1D 对第 341 条表值 + wrap 几何互证）---')
r1_ok = True
sig_rest = {}
for K, ref in REF_341.items():
    e, _, gmax = sigma_1d(K)
    sig_rest[K] = e
    dev = abs(e - ref) / ref
    print('   K = %-4g：sigma_1D = %.8f（第 341 条 %.6f，相对 %.2e，梯度 %.1e）'
          % (K, e, ref, dev, gmax))
    if dev > 1e-5:
        r1_ok = False
e_1d_1, u_1d_1, _ = sigma_1d(1.0)
sig_rest[1.0] = e_1d_1
dev_t = abs(e_1d_1 - sigma_tail(1.0)) / e_1d_1
print('   K = 1.0 ：sigma_1D = %.8f（尾闭式 %.8f，相对 %.2e）' % (e_1d_1, sigma_tail(1.0), dev_t))
if dev_t > 1e-6:
    r1_ok = False
for K in KS:
    e_w = sigma_global_rest(K)
    dev_w = abs(e_w - sig_rest[K]) / sig_rest[K]
    print('   K = %-4g：wrap 复原全局极小 = %.6f，对开链相对 %.2e（判据 <= 5e-3）'
          % (K, e_w, dev_w))
    if dev_w > 5e-3:
        r1_ok = False
print('   [%s] RR-1（反推装配同判据 FAIL 见 RR-2 行，区分力在案）'
      % ('PASS' if r1_ok else 'FAIL'))
print()

# ---------- RR-2 因子 2 归因判定 ----------
print('--- RR-2 因子 2 归因：sigma_rev(K) 对 sigma_1D(2K) 逐档 ---')
r2_ok = True
for K in KS:
    if K not in sig_rev:
        sig_rev[K] = sigma_global_rev(K)
    e2 = sigma_1d(2.0 * K)[0]
    dev = abs(sig_rev[K] - e2) / e2
    print('   K = %-4g：sigma_rev = %.6f，sigma_1D(2K = %.1f) = %.6f，相对 %.2e'
          % (K, sig_rev[K], 2.0 * K, e2, dev))
    if dev > 5e-3:
        r2_ok = False
print('   [%s] RR-2（PASS = 反推装配即复原装配的 2K 重标度，R1 判否完全归因'
      '势项系数误读）' % ('PASS' if r2_ok else 'FAIL'))
print()

# ---------- 乙装置：四档能量与 K=1 分解 ----------
print('--- 乙装置四档（第 599 号协议逐位保持）---')
eB = {}
for K in KS:
    v3_end, e, conv = relax_B(init_beta(N599), K)
    eB[K] = e
    print('   K = %-4g：E_乙 = %.6f（收敛 %s）' % (K, e, conv))
dev_b1 = abs(eB[1.0] - 0.329019) / 0.329019
print('   K=1 基线对第 598/599 条 0.329019：相对 %.2e（判据 < 1e-5）' % dev_b1)
print()

# ---------- RR-3 复原对表判定 ----------
print('--- RR-3 复原对表：Delta(K) = sigma_1D(K) - E_乙(K) ---')
r3_ok = dev_b1 < 1e-5
for K in KS:
    delta = sig_rest[K] - eB[K]
    print('   K = %-4g：sigma_1D = %.6f，E_乙 = %.6f，Delta = %+.6f %s'
          % (K, sig_rest[K], eB[K], delta, '（乙便宜）' if delta > 0 else '【翻转】'))
    if delta <= 0:
        r3_ok = False
print('   嵌入结构不等式重述：E_乙(K) <= sigma_1D(2K)（有嵌入保证的一侧）')
struct_ok = True
for K in KS:
    e2 = sigma_1d(2.0 * K)[0]
    ok = eB[K] <= e2 + 1e-9
    struct_ok = struct_ok and ok
    print('   K = %-4g：E_乙 = %.6f <= sigma_1D(2K) = %.6f [%s]'
          % (K, eB[K], e2, 'PASS' if ok else 'FAIL'))
r3_ok = r3_ok and struct_ok
print('   [%s] RR-3' % ('PASS' if r3_ok else 'FAIL'))
print()

# ---------- RR-4 机制分解更新 ----------
print('--- RR-4 K=1 机制分解更新（甲复原 对 乙；旧条件值 势比 0.114、键比 0.734）---')
pot_a = float(np.sum(1.0 - np.cos(TWO_PI * u_1d_1)))  # 每站点 K=1
bond_a = e_1d_1 - pot_a
v3_end, e_b1, _ = relax_B(init_beta(N599), 1.0)
bond_b, pot_b = decompose_B(v3_end, 1.0)
ratio_pot = pot_b / pot_a
ratio_bond = bond_b / bond_a
print('   甲复原：E = %.6f = 键 %.6f + 势 %.6f' % (e_1d_1, bond_a, pot_a))
print('   乙    ：E = %.6f = 键 %.6f + 势 %.6f' % (e_b1, bond_b, pot_b))
print('   势比 = %.4f（旧 0.114），键比 = %.4f（旧 0.734）' % (ratio_pot, ratio_bond))
r4_ok = ratio_pot < 1.0 and ratio_bond < 1.0
print('   [%s] RR-4（势比 < 1 且 键比 < 1：两机制方向保持）'
      % ('PASS' if r4_ok else 'FAIL'))
print()

def tail_seed(N, K, L=14):
    """第 341 条 §四 指数尾快跳种子（无反壁）：wrap 链中置单壁，
    u_j = eps* e^{kappa j}（跳变左侧）、1 - eps* e^{-kappa(j-1)}（右侧），
    两外侧整数平台，wrap 键带 Q=1。两格种子（eps, 1-eps, 0）的回程
    1-eps -> 0 是一个隐含反壁（下跳 -(1-eps)），K >= 0.3 档被半整数
    势垒困在壁-反壁对定态，不能作平衡种子。"""
    kap = math.acosh(1.0 + 2.0 * math.pi ** 2 * K)
    s = math.exp(-kap)
    e0 = eps_star(K)
    m = N // 2
    v = np.zeros(N)
    for j in range(-L, 1):
        v[m + j] = e0 * s ** (-j)
    for j in range(1, L + 1):
        v[m + j] = 1.0 - e0 * s ** j
    v[m + L + 1:] = 1.0
    return v


# ---------- RR-5 快跳支持有性判定 ----------
print('--- RR-5 快跳支持有性：复原 wrap 装配中尾剖面 eps* 种子终态 = 全局极小 ---')
r5_ok = True
for K in KS:
    es = eps_star(K)
    v_sd, e_sd, conv_sd = relax_rest(tail_seed(N599, K), K)
    e_glob = sigma_global_rest(K)
    dev = abs(e_sd - e_glob) / e_glob
    _, e_two, _ = relax_rest(two_seed(N599, es), K)
    print('   K = %-4g：eps* = %.4f，尾种子终态 = %.8f，全局极小 = %.8f，'
          '相对 %.2e（收敛 %s）；两格种子对照 = %.4f（隐含反壁，K >= 0.3 '
          '档困于壁-反壁对定态）' % (K, es, e_sd, e_glob, dev, conv_sd, e_two))
    if dev > 1e-8:
        r5_ok = False
print('   对照：两格种子在 K >= 0.3 档不到达全局极小，本判据非恒真。')
print('   [%s] RR-5' % ('PASS' if r5_ok else 'FAIL'))
print()

# ---------- 图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.4))
Kc = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0]
curve_rest, curve_rev, curve_B = [], [], []
for K in Kc:
    e, _, _ = sigma_1d(K)
    curve_rest.append(e)
    curve_rev.append(sigma_global_rev(K))
    v3e, eb, _ = relax_B(init_beta(N599), K)
    curve_B.append(eb)
ax1.semilogx(Kc, curve_rest, 'o-', color='#1f77b4', label='复原 sigma_1D(K)（每站点 K）')
ax1.semilogx(list(REF_341.keys()), list(REF_341.values()), 's', color='#9467bd',
             label='第 341 条表值')
ax1.semilogx(Kc, curve_rev, '^--', color='#ff7f0e', label='反推装配（每站点 2K）')
ax1.semilogx(Kc, curve_B, 'd-', color='#d62728', label='乙 E_位错(K)（FK 三分量）')
ax1.axhline(0.5 - 1.0 / (4.0 * math.pi ** 2), color='gray', ls=':', lw=1,
            label='大 K 渐近 0.5 - 1/(4π²)')
ax1.set_xlabel('K（对数轴）')
ax1.set_ylabel('张力 / 位错能量')
ax1.set_title('复原对表（第 818 号）', fontsize=10)
ax1.legend(fontsize=7.5)

bars = [pot_a, pot_b, bond_a, bond_b]
ax2.bar(['势_甲复原', '势_乙', '键_甲复原', '键_乙'], bars,
        color=['#ff7f0e', '#2ca02c', '#ff7f0e', '#2ca02c'])
for i, b in enumerate(bars):
    ax2.text(i, b + 0.006, '%.4f' % b, ha='center', fontsize=9)
ax2.set_ylabel('K=1 能量构成')
ax2.set_title('K=1 分解更新：势比 %.3f（旧 0.114），键比 %.3f（旧 0.734）'
              % (ratio_pot, ratio_bond), fontsize=10)

Ks2 = np.array(KS)
sig_rev_k = [sig_rev[K] for K in KS]
sig_2k = [sigma_1d(2.0 * K)[0] for K in KS]
lim = [0.3, 0.55]
ax3.plot(lim, lim, 'k-', lw=0.8, label='对角线（逐档相等）')
ax3.plot(sig_2k, sig_rev_k, 'o', color='#1f77b4')
for K, x, y in zip(KS, sig_2k, sig_rev_k):
    ax3.annotate('K=%.1f' % K, (x, y), textcoords='offset points',
                 xytext=(6, -10), fontsize=8)
ax3.set_xlim(lim); ax3.set_ylim(lim)
ax3.set_xlabel('sigma_1D(2K)（复原装置在 2K 档）')
ax3.set_ylabel('sigma_rev(K)（反推装配）')
ax3.set_title('因子 2 归因：两装置逐档重合', fontsize=10)
ax3.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG, dpi=150)
plt.close(fig)
print('图已存 images/p818_restored_tension.png')
print()

# ---------- 汇总 ----------
print('=' * 76)
print('汇总（第 818 号）：')
print('  自检  SC-1 %s，SC-2 %s，SC-3 %s，SC-4 %s'
      % tuple('PASS' if x else 'FAIL' for x in [sc1_ok, sc2_ok, sc3_ok, sc4_ok]))
print('  判据  RR-1 %s，RR-2 %s，RR-3 %s，RR-4 %s，RR-5 %s'
      % tuple('PASS' if x else 'FAIL' for x in [r1_ok, r2_ok, r3_ok, r4_ok, r5_ok]))
print('  K=1 复原对表：sigma_1D = %.6f，E_乙 = %.6f，差 %+.6f'
      % (e_1d_1, eB[1.0], e_1d_1 - eB[1.0]))
print('  （第 599 号条件值：差 +0.1588，甲为反推装配全局极小 0.4878）')
print('  势比 %.4f（旧 0.114），键比 %.4f（旧 0.734）' % (ratio_pot, ratio_bond))
print('判读与登记见验证注记。')
print('运行时间 %.1f 秒' % (time.time() - T_START))
