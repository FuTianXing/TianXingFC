# -*- coding: utf-8 -*-
r"""p2179_tree_background_efficiency.py

判据第 2179 号：P4-6 判决侧联合树的背景与效率条件——
两步三分类树的背景 q、效率 eta 预算与误分类账。

背景：第 2170 号把 O1/O3（第一步判乙）与 O2（第二步甲/丙）合成两步树，
只在名义 eta=1,q=0 下算过；第 2168 号给了 O2 的效率与背景条件；
第 2175 号给了 O1 真序一般谱下界。本轮把 eta 与 q 并进整棵树，给：
  - 第一步「O1 或 O3」的高统计标定（观测排序、iid sigma=10 名义档）；
  - 效率仅缩放预算：Step1 一份 200 事件记录耗 1/eta 次原始测量，
    O2 候选 N_sig=22443/eta，M2=N_sig/256（名义档 87.7/eta 次）；
    误差不变（条件于 200 事件记录上的 O1/O3 检出、误报不变）；
  - 未知背景 q：零事件规则，N2=N_sig，rho=q/(eta p_w)：
    甲→丙 e^{-9(1+rho)}、丙→甲 1-e^{-9rho}；仅当 rho<=~0.005 才使
    整树总误分类 <=2%（第 2168 号 q<=0.077 eta p0 只保 P(0|丙)>=0.5）；
  - 已知背景 q：计数比较，N2=N_sig (1+2 rho)，两泊松最优阈值 t：
    误差由精确 Poisson 尾给出，rho=0.01 至 100 整树总误分类仍 <=2%
    （预算按 1+2rho 膨胀）；
  - 完整 3x3 混淆矩阵、等先验期望预算与各政策表。
  p_w=9/22443（名义 sigma=10 最优窗早事件概率），p_B=0.0375/256
  （第 2170 号 J5 乙窗早事件率，用于乙漏检时 O2 判甲/丙分摊）。

判据先立（J1 至 J7）：
  J1 第一步 OR 高统计标定（M=4000）：乙检出 d in[0.98,0.995]、
     甲/丙误报 a,c in[0.001,0.006]；复现第 2170 号 OR 规则 j4 iid10。
  J2 效率单变量（q=0，eta=1,0.75,0.5,0.25,0.1）：
     N_sig*eta=22443（差<=1e-6）；N2=22443/eta、M2=87.7/eta；
     整树总误分类不随 eta 变（差<=1e-12）；期望预算*eta 常数；
     名义 eta=1 总误分类 in[0.004,0.007]、期望 in[55,62]。
  J3 未知背景零事件（rho=q/(eta p_w) 九档 0 至 0.077）：
     误差随 rho 单调不降；总误分类=2% 的 rho* in[0.004,0.006]；
     rho=0.077 时 P(0|丙)>=0.49 且总误分类>=0.15（2168 的 0.077
     只保丙零概率≥0.5，不保整树<=2%）；rho=0.001/0.005 的 MC
     （M=20000）与解析误差差<=0.004。
  J4 已知背景计数比较（rho=0.01,0.1,0.5,1,5）：
     N2/N_sig=1+2rho；最优阈值使误差 diag；整树总误分类<=0.02 且
     随 rho 不降；rho=5 总误分类<=0.02、M2=11*87.7=964.7 次；
     rho=0.5/5 的 MC（M=20000）与解析误差差<=0.005。
  J5 eta 与 q 联合（已知 rho=0.5/1/5 与未知 rho=0.002）：
     同 rho 不同 eta 的 O2 误差与整树总误分类一致（差<=1e-12），
     M2 按 (1+2rho)/eta 缩放、误差只依 rho；未知同 rho 亦然。
  J6 完整 3x3 混淆矩阵与期望预算（六情形）：
     每行和=1（差<=1e-12）；总误分类与解析式一致；
     S0(eta1,q0) in[0.004,0.007]、S1(eta.5,q0) 与 S0 同误差；
     S2(eta1,已知rho.5) in[0.012,0.016]；
     S5(eta.5,已知rho5)<=0.02 且 M2=964.7 次。
  J7 背景政策分界：
     未知零事件阈值 rho_u in[0.004,0.006]；已知计数比较在
     rho=5、100 下总误分类仍<=0.02（地板上限≈0.017）；rho=0.005 时
     已知误差<=0.01 而未知误差>=0.018（校准把可容忍背景抬高约
     100 倍）；rho=0.077 未知总误差>=0.15。

可逆性等级：判据稳健（解析 Poisson 尾 + 精确最优阈值 + 高统计 MC 复核；
结论只用两步树概率分解与 N2 预算缩放）。

边界：第一步 O1/O3 用第 2170 号观测排序、iid sigma=10 名义档；
效率只缩预算、不改条件于 200 事件记录上的 O1/O3 检出（均匀稀疏抽样
近似）；背景 q 只进 O2 早窗（步一忽略早窗背景）；p_w、p_B 取第 2168、
2170 号名义值（sigma_t=10 最优窗 c=18）；模型单位、无真实装置；
不判哪一候选为真。
"""
import json
import math
import os
import numpy as np
from scipy.stats import poisson
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

SEED = 20261227
L_GRID = 16
N_EV = 200
A_SLOPE = 3.0
GAMMA_NUC = 1e-2
T_WIN = (1.0/0.5**2 - 1.0)/(2.0*((0.05 + 0.05**2)*GAMMA_NUC/math.sqrt(2.0)))
Z_C = 3.0/math.sqrt(N_EV - 3.0)
MU_C = 7.3
P0 = 1.0 - math.exp(-GAMMA_NUC*0.05)
N0 = 9.0/P0
N_SIG = 22443.0
P_W = 9.0/N_SIG
P_B = 0.0375/256.0
M2_0 = N_SIG/256.0
IX, IY = np.meshgrid(np.arange(L_GRID), np.arange(L_GRID), indexing='ij')
DMAP = np.empty((L_GRID*L_GRID, L_GRID*L_GRID))
for _c in range(L_GRID*L_GRID):
    _cx, _cy = _c // L_GRID, _c % L_GRID
    DMAP[_c] = np.sqrt((IX - _cx)**2 + (IY - _cy)**2).ravel()

RESULTS = []


def report(tag, ok, detail=''):
    RESULTS.append((tag, bool(ok), detail))
    print(('[PASS] ' if ok else '[FAIL] ') + tag + '  ' + detail)


def gen_tv(rng, cand):
    if cand == '甲':
        return rng.exponential(1.0/GAMMA_NUC, size=L_GRID*L_GRID)
    if cand == '丙':
        return T_WIN + rng.exponential(1.0/GAMMA_NUC, size=L_GRID*L_GRID)
    sp = int(rng.integers(0, L_GRID*L_GRID))
    sx, sy = sp % L_GRID, sp // L_GRID
    t0 = rng.exponential(1.0/GAMMA_NUC)
    return (t0 + A_SLOPE*np.sqrt((IX - sx)**2 + (IY - sy)**2)).ravel()


def step1_rates(M=4000):
    rates = {}
    for cand in ['甲', '乙', '丙']:
        rng = np.random.default_rng(SEED + {'甲': 1, '乙': 2, '丙': 3}[cand])
        hit_o1 = 0
        hit_or = 0
        for _ in range(M):
            tv = gen_tv(rng, cand)
            t = tv + rng.normal(0.0, 10.0, size=tv.size)
            order = np.argsort(t)[:N_EV]
            d = DMAP[int(order[0])][order]
            dt = t[order] - t[order[0]]
            r = float(np.corrcoef(d, dt)[0, 1])
            xs = (order % L_GRID).astype(float)
            ys = (order // L_GRID).astype(float)
            mu = float(np.mean(np.sqrt(np.diff(xs)**2 + np.diff(ys)**2)))
            o1 = math.atanh(max(-0.999999, min(0.999999, r))) > Z_C
            hit_o1 += int(o1)
            hit_or += int(o1 or (mu < MU_C))
        rates[cand] = dict(det_or=hit_or/M, det_o1=hit_o1/M)
    return rates


def o2_known_errors(rho):
    """已知 q 计数比较：N2=N_sig(1+2rho)，精确 Poisson 最优阈值。"""
    if rho <= 0:
        return math.exp(-9.0), 0.0, 0
    ratio = 1.0 + 2.0*rho
    lamC = 9.0*ratio*rho
    lamA = 9.0*ratio*(1.0 + rho)
    tlo = max(0, int(lamC - 10.0*math.sqrt(lamC + 1.0)) - 2)
    thi = int(lamA + 10.0*math.sqrt(lamA + 1.0)) + 2
    best = None
    for t in range(tlo, thi + 1):
        eA = float(poisson.cdf(t, lamA))
        eC = float(1.0 - poisson.cdf(t, lamC))
        if best is None or eA + eC < best[0]:
            best = (eA + eC, t, eA, eC)
    return best[2], best[3], best[1]


def o2_known_mc(rho, t, M, seed):
    ratio = 1.0 + 2.0*rho
    lamC = 9.0*ratio*rho
    lamA = 9.0*ratio*(1.0 + rho)
    rng = np.random.default_rng(seed)
    xa = rng.poisson(lamA, size=M)
    xc = rng.poisson(lamC, size=M)
    eA = float(np.mean(xa <= t))
    eC = float(np.mean(xc > t))
    return eA, eC


def tree_err(d, a, c, eA, eC):
    return ((1.0 - d) + a + c + (1.0 - a)*eA + (1.0 - c)*eC)/3.0


def expected_cost(d, a, c, eta, m2):
    c1 = 1.0/eta
    cA = a*c1 + (1.0 - a)*m2
    cC = c*c1 + (1.0 - c)*m2
    cB = d*c1 + (1.0 - d)*m2
    return (cA + cB + cC)/3.0


def confusion(d, a, c, eta, m2, q, eA, eC, rule, t, rho):
    # rows true A,B,C; cols judge A,B,C
    M = np.zeros((3, 3))
    M[0, 1] = a
    M[0, 2] = (1.0 - a)*eA
    M[0, 0] = 1.0 - M[0, 1] - M[0, 2]
    M[1, 1] = d
    # B missed -> O2; early count ~ Poisson(N2*(eta*pB + q))
    lamB = (N_SIG/eta if rule == 'zero' else N_SIG*(1.0 + 2.0*rho)/eta)*(eta*P_B + q)
    if rule == 'zero':
        p_judge_C = float(math.exp(-lamB))
    else:
        p_judge_C = float(poisson.cdf(t, lamB))
    M[1, 2] = (1.0 - d)*p_judge_C
    M[1, 0] = 1.0 - M[1, 1] - M[1, 2]
    M[2, 1] = c
    M[2, 0] = (1.0 - c)*eC
    M[2, 2] = 1.0 - M[2, 1] - M[2, 0]
    return M


# ================= J1 第一步 OR 高统计标定 =================
print('=== J1 第一步 OR 标定（M=4000）===')
rates = step1_rates(4000)
d = rates['乙']['det_or']
a = rates['甲']['det_or']
c = rates['丙']['det_or']
ok_j1 = (0.98 <= d <= 0.995 and 0.001 <= a <= 0.006 and 0.001 <= c <= 0.006)
report('J1 OR 规则高统计：乙检出 in[0.98,0.995]、甲丙误报 in[0.001,0.006]', ok_j1,
       'd %.4f、a %.4f、c %.4f；O1-only 对照 %.4f/%.4f/%.4f'
       % (d, a, c, rates['甲']['det_o1'], rates['乙']['det_o1'], rates['丙']['det_o1']))

# ================= J2 效率单变量 =================
print('=== J2 效率单变量（q=0）===')
ETAS = [1.0, 0.75, 0.5, 0.25, 0.1]
eA0 = math.exp(-9.0)
eC0 = 0.0
base_err = tree_err(d, a, c, eA0, eC0)
base_cost = expected_cost(d, a, c, 1.0, M2_0)
J2 = {}
ok_j2 = True
for eta in ETAS:
    nsig = N_SIG/eta
    m2 = nsig/256.0
    err = tree_err(d, a, c, eA0, eC0)
    cost = expected_cost(d, a, c, eta, m2)
    J2[eta] = dict(N=nsig, M2=m2, err=err, expected=cost)
    ok_j2 &= (abs(nsig*eta - N_SIG) <= 1e-6 and abs(m2 - M2_0/eta) <= 1e-9)
    ok_j2 &= (abs(err - base_err) <= 1e-12)
    ok_j2 &= (abs(cost*eta - base_cost) <= 1e-6)
ok_j2 &= (0.004 <= base_err <= 0.007 and 55.0 <= base_cost <= 62.0)
report('J2 效率：N2=22443/eta、误差不变、期望预算×eta 常数', ok_j2,
       'eta=1: err %.4f 期望 %.2f M2 %.1f；eta=0.5: err %.4f 期望 %.2f M2 %.1f；eta=0.1: 期望 %.1f'
       % (base_err, base_cost, M2_0, J2[0.5]['err'], J2[0.5]['expected'], J2[0.5]['M2'], J2[0.1]['expected']))

# ================= J3 未知背景零事件 =================
print('=== J3 未知背景零事件（N2=N_sig）===')
RHOS_U = [0.0, 0.0005, 0.001, 0.002, 0.003, 0.004, 0.005, 0.01, 0.077]
J3 = {}
ok_j3 = True
prev = -1.0
for rho in RHOS_U:
    eA = math.exp(-9.0*(1.0 + rho))
    eC = 1.0 - math.exp(-9.0*rho)
    err = tree_err(d, a, c, eA, eC)
    J3[rho] = dict(eA=eA, eC=eC, err=err)
    ok_j3 &= (err >= prev - 1e-12)
    prev = err
ok_j3 &= (J3[0.0]['err'] == base_err)
ok_j3 &= (J3[0.077]['eC'] >= 0.49 and J3[0.077]['err'] >= 0.15)
# 2% 阈值 rho*
lo, hi = 0.001, 0.02
for _ in range(60):
    mid = 0.5*(lo + hi)
    eA = math.exp(-9.0*(1.0 + mid)); eC = 1.0 - math.exp(-9.0*mid)
    if tree_err(d, a, c, eA, eC) < 0.02:
        lo = mid
    else:
        hi = mid
rho_star = 0.5*(lo + hi)
ok_j3 &= (0.004 <= rho_star <= 0.006)
# MC 复核两个点（Poisson 尾）
ok_mc3 = True
rng = np.random.default_rng(SEED + 30)
for rho in [0.001, 0.005]:
    N = 20000
    eA, eC = J3[rho]['eA'], J3[rho]['eC']
    xa = rng.poisson(9.0*(1.0 + rho), size=N)
    xc = rng.poisson(9.0*rho, size=N)
    eA_mc = float(np.mean(xa <= 0))
    eC_mc = float(np.mean(xc > 0))
    ok_mc3 &= (abs(eA_mc - eA) <= 0.004 and abs(eC_mc - eC) <= 0.004)
report('J3 未知背景零事件：误差单调、rho* in[0.004,0.006]、0.077 只保抛硬币', ok_j3 and ok_mc3,
       'rho* %.5f；rho=.001 err %.4f；rho=.005 err %.4f；rho=.077 P0丙 %.3f err %.3f'
       % (rho_star, J3[0.001]['err'], J3[0.005]['err'], math.exp(-9*0.077), J3[0.077]['err']))

# ================= J4 已知背景计数比较 =================
print('=== J4 已知背景计数比较（N2=N_sig(1+2rho)）===')
RHOS_K = [0.01, 0.1, 0.5, 1.0, 5.0]
J4 = {}
ok_j4 = True
prev = -1.0
for rho in RHOS_K:
    eA, eC, t = o2_known_errors(rho)
    ratio = 1.0 + 2.0*rho
    err = tree_err(d, a, c, eA, eC)
    J4[rho] = dict(eA=eA, eC=eC, t=t, ratio=ratio, err=err, M2=M2_0*ratio)
    ok_j4 &= (err <= 0.02 and err >= prev - 1e-12)
    prev = err
    ok_j4 &= (abs(ratio - (1.0 + 2.0*rho)) <= 1e-12)
ok_j4 &= (J4[5.0]['err'] <= 0.02 and abs(J4[5.0]['M2'] - 11.0*M2_0) <= 1e-9)
ok_mc4 = True
for rho, seed in [(0.5, SEED+40), (5.0, SEED+41)]:
    N = 20000
    t = J4[rho]['t']
    eA_mc, eC_mc = o2_known_mc(rho, t, N, seed)
    ok_mc4 &= (abs(eA_mc - J4[rho]['eA']) <= 0.005 and abs(eC_mc - J4[rho]['eC']) <= 0.005)
report('J4 已知背景：N2 比=1+2rho、误差<=0.02 且不降、rho=5 M2=11x；MC 复核', ok_j4 and ok_mc4,
       'rho=.01: t=%d eA %.4f eC %.4f err %.4f；rho=.5: t=%d err %.4f；rho=5: t=%d err %.4f M2 %.1f'
       % (J4[0.01]['t'], J4[0.01]['eA'], J4[0.01]['eC'], J4[0.01]['err'],
          J4[0.5]['t'], J4[0.5]['err'], J4[5.0]['t'], J4[5.0]['err'], J4[5.0]['M2']))

# ================= J5 eta 与 q 联合 =================
print('=== J5 eta 与 q 联合（误差只依 rho，预算按 1/eta 与 1+2rho）===')
PAIRS_K = [(1.0, 0.5), (0.75, 0.5), (0.5, 0.5), (0.25, 1.0), (0.1, 1.0), (0.5, 5.0)]
J5 = {}
ok_j5 = True
for eta, rho in PAIRS_K:
    eA, eC, t = o2_known_errors(rho)
    err = tree_err(d, a, c, eA, eC)
    m2 = N_SIG*(1.0 + 2.0*rho)/(eta*256.0)
    cost = expected_cost(d, a, c, eta, m2)
    J5[(eta, rho)] = dict(eA=eA, eC=eC, err=err, M2=m2, expected=cost)
for eta in [0.75, 0.5, 0.25, 0.1]:
    for rho in [0.5, 1.0, 5.0]:
        if (eta, rho) in J5 and (1.0, rho) in J5:
            ok_j5 &= (abs(J5[(eta, rho)]['err'] - J5[(1.0, rho)]['err']) <= 1e-12)
            ok_j5 &= (abs(J5[(eta, rho)]['M2'] - J5[(1.0, rho)]['M2']/eta) <= 1e-9)
for eta, rho in [(1.0, 0.002), (0.5, 0.002), (0.1, 0.002)]:
    eA = math.exp(-9.0*(1.0 + rho)); eC = 1.0 - math.exp(-9.0*rho)
    J5[(eta, -rho)] = dict(eA=eA, eC=eC, err=tree_err(d, a, c, eA, eC),
                           M2=N_SIG/(eta*256.0))
ok_j5 &= abs(J5[(0.5, -0.002)]['err'] - J5[(1.0, -0.002)]['err']) <= 1e-12
report('J5 eta-q 联合：同 rho 误差不变、M2 按 1/eta 缩放（已知与未知均验）', ok_j5,
       '已知 rho=.5: eta1 M2 %.1f、eta.5 M2 %.1f err %.4f；已知 rho=1: eta.25 M2 %.1f err %.4f；未知 rho=.002: eta.5 err %.4f'
       % (J5[(1.0, 0.5)]['M2'], J5[(0.5, 0.5)]['M2'], J5[(0.5, 0.5)]['err'],
          J5[(0.25, 1.0)]['M2'], J5[(0.25, 1.0)]['err'], J5[(0.5, -0.002)]['err']))

# ================= J6 完整混淆矩阵与预算 =================
print('=== J6 完整 3x3 混淆矩阵与期望预算（六情形）===')
SC = [
    ('S0_eta1_q0', 1.0, 0.0, 'zero'),
    ('S1_eta0.5_q0', 0.5, 0.0, 'zero'),
    ('S2_eta1_known.5', 1.0, 0.5, 'known'),
    ('S3_eta0.5_known1', 0.5, 1.0, 'known'),
    ('S4_eta1_unk.001', 1.0, 0.001, 'unknown'),
    ('S5_eta0.5_known5', 0.5, 5.0, 'known'),
]
J6 = {}
ok_j6 = True
for name, eta, rho, mode in SC:
    if mode == 'known':
        eA, eC, t = o2_known_errors(rho)
        m2 = N_SIG*(1.0 + 2.0*rho)/(eta*256.0)
        q = rho*eta*P_W
        rule = 'known'
    elif mode == 'unknown':
        eA = math.exp(-9.0*(1.0 + rho)); eC = 1.0 - math.exp(-9.0*rho)
        m2 = N_SIG/(eta*256.0)
        q = rho*eta*P_W
        t = 0
        rule = 'zero'
    else:
        eA = math.exp(-9.0); eC = 0.0
        m2 = N_SIG/(eta*256.0)
        q = 0.0
        t = 0
        rule = 'zero'
    M = confusion(d, a, c, eta, m2, q, eA, eC, rule, t, rho)
    err = tree_err(d, a, c, eA, eC)
    cost = expected_cost(d, a, c, eta, m2)
    J6[name] = dict(eta=eta, rho=rho, mode=mode, eA=eA, eC=eC, M2=m2,
                    q=q, err=err, expected=cost, conf=M.tolist())
    ok_j6 &= all(abs(M[i].sum() - 1.0) <= 1e-12 for i in range(3))
    ok_j6 &= (abs((3.0 - np.trace(M))/3.0 - err) <= 1e-12)
ok_j6 &= (0.004 <= J6['S0_eta1_q0']['err'] <= 0.007 and 55.0 <= J6['S0_eta1_q0']['expected'] <= 62.0)
ok_j6 &= (abs(J6['S0_eta1_q0']['err'] - J6['S1_eta0.5_q0']['err']) <= 1e-12)
ok_j6 &= (0.012 <= J6['S2_eta1_known.5']['err'] <= 0.016)
ok_j6 &= (J6['S5_eta0.5_known5']['err'] <= 0.02 and abs(J6['S5_eta0.5_known5']['M2'] - 11.0*M2_0/0.5) <= 1e-6)
report('J6 六情形矩阵：行和=1、总误差与解析一致、S0/S1 同误差、S2/S5 范围', ok_j6,
       'S0 err %.4f 期望 %.2f；S1 期望 %.2f；S2 err %.4f 期望 %.2f；S5 err %.4f M2 %.1f 期望 %.1f'
       % (J6['S0_eta1_q0']['err'], J6['S0_eta1_q0']['expected'],
          J6['S1_eta0.5_q0']['expected'], J6['S2_eta1_known.5']['err'],
          J6['S2_eta1_known.5']['expected'], J6['S5_eta0.5_known5']['err'],
          J6['S5_eta0.5_known5']['M2'], J6['S5_eta0.5_known5']['expected']))

# ================= J7 背景政策分界 =================
print('=== J7 背景政策分界 ===')
eA5, eC5, t5 = o2_known_errors(5.0)
eA100, eC100, t100 = o2_known_errors(100.0)
err_known_100 = tree_err(d, a, c, eA100, eC100)
eAu = math.exp(-9.0*(1.0 + 0.005)); eCu = 1.0 - math.exp(-9.0*0.005)
err_unknown_005 = tree_err(d, a, c, eAu, eCu)
eAk005, eCk005, tk005 = o2_known_errors(0.005)
err_known_005 = tree_err(d, a, c, eAk005, eCk005)
ok_j7 = (0.004 <= rho_star <= 0.006
         and J4[5.0]['err'] <= 0.02 and err_known_100 <= 0.02
         and err_known_005 <= 0.01 and err_unknown_005 >= 0.018
         and J3[0.077]['err'] >= 0.15)
report('J7 政策分界：未知 rho*~0.005；已知 rho=5/100<=0.02；rho=.005 已知<=.01 未知>=.018', ok_j7,
       'rho_u* %.5f；已知 rho=100 err %.4f（M2 比 %g）；rho=.005 已知 err %.4f 未知 err %.4f；unknown .077 err %.3f'
       % (rho_star, err_known_100, 1.0 + 2.0*100, err_known_005, err_unknown_005, J3[0.077]['err']))

# ---------------- 汇总 ----------------
print('=== 汇总 ===')
n_pass = sum(1 for _, ok, _ in RESULTS if ok)
print('%d/%d 通过' % (n_pass, len(RESULTS)))

out = {
    'step1': rates,
    'J2': {str(k): v for k, v in J2.items()},
    'J3': {'%g' % k: v for k, v in J3.items()},
    'rho_star': rho_star,
    'J4': {'%g' % k: v for k, v in J4.items()},
    'J5': {'%g_%g' % k: v for k, v in J5.items()},
    'J6': J6,
    'J7': {'rho_star': rho_star, 'known_100': err_known_100,
           'unknown_005': err_unknown_005, 'known_005': err_known_005,
           'rho5_ratio': 11.0},
}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_p2179_results.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# ---------------- 图 ----------------
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
ax = axes[0, 0]
et = np.array(ETAS)
ax.plot(et, [J2[e]['expected'] for e in ETAS], 'o-', label='期望测量数')
ax.plot(et, [J2[e]['M2'] for e in ETAS], 's--', label='O2 M2')
ax.set_xlabel('效率 eta'); ax.set_ylabel('测量次数')
ax.set_title('(a) 效率缩放预算（q=0）'); ax.legend(); ax.grid(alpha=0.3)

ax = axes[0, 1]
rs = np.array(RHOS_U)
ax.plot(rs, [J3[r]['err'] for r in RHOS_U], 'o-', label='未知 q（零事件）')
ax.axhline(0.02, color='gray', ls='--', label='2% 线')
ax.set_xlabel('rho = q/(eta p_w)'); ax.set_ylabel('整树总误分类')
ax.set_title('(b) 未知背景零事件：误差随 q 上升'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1, 0]
rks = np.array(RHOS_K)
ax.plot(rks, [J4[r]['err'] for r in RHOS_K], 'o-', label='已知 q（计数比较）')
ax.plot(rks, [1.0 + 2.0*r for r in RHOS_K], 's--', label='N2/N_sig = 1+2rho')
ax.set_xscale('log'); ax.set_xlabel('rho = q/(eta p_w)')
ax.set_ylabel('误差 / 预算比')
ax.set_title('(c) 已知背景：误差<2%、预算线性'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1, 1]
names = [n for n, _, _, _ in SC]
errs = [J6[n]['err'] for n in names]
costs = [J6[n]['expected'] for n in names]
ax.bar(range(len(names)), errs, color='#4C78A8', alpha=0.8, label='总误分类')
ax2 = ax.twinx()
ax2.plot(range(len(names)), costs, 'ro-', label='期望测量数')
ax.set_xticks(range(len(names)))
ax.set_xticklabels([n.replace('_', ' ') for n in names], rotation=20, fontsize=7)
ax.set_ylabel('总误分类'); ax2.set_ylabel('期望测量数')
ax.set_title('(d) 六情形：误分类与预算'); ax.legend(loc='upper left', fontsize=7); ax2.legend(loc='upper right', fontsize=7); ax.grid(alpha=0.3)

plt.tight_layout()
outfig = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'images', 'p2179_tree_background_efficiency.png')
plt.savefig(outfig, dpi=150)
print('图已存：' + outfig)
