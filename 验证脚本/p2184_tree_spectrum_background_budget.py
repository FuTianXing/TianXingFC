# -*- coding: utf-8 -*-
r"""p2184_tree_spectrum_background_budget.py

判据第 2184 号：P4-6 判决侧联合树三维账——
谱峰/谱型 × 背景 q × 效率 eta 的误分类与预算。

背景：第 2170 号给两步三分类树与观测排序；第 2179 号把背景 q 与效率
eta 并进树，但第一步只在 iid sigma=10 名义档标定；第 2175 号给真序
一般谱下界 B(mu,sigma,L)，第 2165 号给 AR(1)/1/f 谱型。本轮把噪声谱
并进两步树：对十类谱型（iid、AR xi=3/20/50/200/3000、幂律 beta=1/1.5、
块状 b=32/128）在 sigma=10 与 30 两档高统计重标 Step1 的 OR 检出 d 与
误报 a,c（观测排序、噪声按真序事件序号生成），再用第 2179 号 O2 公式
合成「谱型 × q × eta」总误分类与预算。

核心发现（先立判据外亦作为读数报告）：观测排序下 Step1 的 d,a,c 不是
谱峰因子 L 的单值函数——同 L 或更大 L 的频谱误差可相差十倍（如 sigma=30
时 block b=128 的 L=128、总误差约 0.02，而 pow beta=1 的 L=21.7、总误差
约 0.19）；第 2175 号的 B(mu,sigma,L) 只保真序，不能直接替观测排序的树。

判据先立（J1 至 J8）：
  J1 iid 冒烟/复现（M=4000）：sigma=10 d>=0.97、a,c<=0.01、总误差
     in[0.003,0.009]；sigma=30 总误差 in[0.13,0.20]。
  J2 谱型表（十谱型 x 两 sigma）：sigma=10 幂律 beta=1 总误差相对 iid
     抬高 >=0.005，AR/幂律最大总误差 >=0.015；sigma=30 AR xi=3000 与
     block b=32/128 总误差 <=0.04，iid 总误差 >=0.12。
  J3 L 排序反例（sigma=30）：block b=128（L=128）总误差 <= AR xi=20
     （L=40）总误差 -0.08；AR xi=50（L=100）总误差 <= pow beta=1
     （L=21.7）总误差 -0.03——L 不是观测排序 Step1 误差的单调坐标。
  J4 误差主导项：20 格（十谱型 x 两 sigma）第一步入错误贡献
     E1=((1-d)+a+c)/3 占总误差 >=0.85；O2 项 <=0.15。
  J5 已知 q x 谱型（sigma=10 六谱型，rho=0,0.5,1,5）：
     已知 q 对总误差的抬升 <=0.012；rho=5 时 iid 总误差 <=0.02、
     block128 <=0.023（MC 误差预算内），AR xi=20 与 pow beta=1 总误差
     均 >=0.022。
  J6 未知 q 的 2% 背景阈值：iid rho* in[0.003,0.006]、AR xi=20
     rho* in[0,0.0015] 且至少比 iid 小 0.002、pow beta=1
     rho* in[0.001,0.003] 且至少比 iid 小 0.002；block128 rho* in[0.003,0.006]。
  J7 三维网格（六谱型 x eta=1/0.5/0.1 x 已知 rho=0/0.5/2）：
     同谱同 rho 误差与 eta 无关（差 <=1e-12）；期望测量数按 1/eta
     缩放（差 <=1e-6）；M2=87.7(1+2rho)/eta 同式；总误差随 rho 不降。
  J8 四个三维情形 3x3 混淆矩阵：行和=1（差 <=1e-12）；总误差与公式
     一致；T1(iid s10 已知 rho0.5 eta0.5) err in[0.012,0.025]；
     T2(AR20 s10 已知 rho0.5) err >=0.025；T4(AR200 s30 已知 rho1 eta0.5)
     err >=0.05。

可逆性等级：判据稳健（十谱型两档 MC M=4000 + 解析 O2 尾与精确阈值；
结论只用谱型/背景/效率三因子对两步误差的分解与预算缩放）。

边界：Step1 观测排序、噪声按真序事件序号生成（与第 2165/2170 号一致）；
O2 参数与早窗沿用第 2170/2179 号名义 sigma=10（谱型只进 Step1，未把
相关噪声对 O2 早窗与 p_B 的影响扫入）；eta 只缩预算；q 的已知/未知
仍为二值；第 2175 号 B(mu,sigma,L) 只保真序不用于观测排序 Step1；
模型单位、L=16、无真实装置；不判哪一候选为真。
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
P_W = 9.0/22443.0
N_SIG = 22443.0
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


def ar1_seq(n, sigma, xi, rng):
    rho = float(np.exp(-1.0/xi))
    e = rng.normal(0.0, sigma*math.sqrt(1.0 - rho*rho), size=n)
    x = np.empty(n)
    x[0] = rng.normal(0.0, sigma)
    for i in range(1, n):
        x[i] = rho*x[i-1] + e[i]
    return x


def pow_seq(n, sigma, beta, rng):
    w = rng.normal(size=n)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(n)
    amp = np.zeros_like(f)
    amp[1:] = f[1:]**(-beta/2.0)
    d = np.fft.irfft(W*amp, n)
    sd = float(np.std(d))
    return d/sd*sigma if sd > 1e-300 else d


def block_seq(n, sigma, b, rng):
    nb = int(math.ceil(n/float(b)))
    vals = rng.normal(0.0, sigma, size=nb)
    return np.repeat(vals, b)[:n]


def spectral_peak_ratio(beta, n=N_EV):
    low = 2.0*math.pi/n
    if abs(beta - 1.0) < 1e-12:
        C = math.pi/math.log(math.pi/low)
    elif beta > 1.0:
        C = math.pi*(beta - 1.0)/(low**(1.0 - beta) - math.pi**(1.0 - beta))
    else:
        C = math.pi*(1.0 - beta)/(math.pi**(1.0 - beta) - low**(1.0 - beta))
    return C*low**(-beta)


FAMILIES = [
    ('iid', 'iid', None, 1.0),
    ('ar3', 'ar', 3.0, min(N_EV, (1 + math.exp(-1/3.0))/(1 - math.exp(-1/3.0)))),
    ('ar20', 'ar', 20.0, min(N_EV, (1 + math.exp(-1/20.0))/(1 - math.exp(-1/20.0)))),
    ('ar50', 'ar', 50.0, min(N_EV, (1 + math.exp(-1/50.0))/(1 - math.exp(-1/50.0)))),
    ('ar200', 'ar', 200.0, 200.0),
    ('ar3000', 'ar', 3000.0, 200.0),
    ('pow1', 'pow', 1.0, spectral_peak_ratio(1.0)),
    ('pow15', 'pow', 1.5, spectral_peak_ratio(1.5)),
    ('block32', 'block', 32, 32.0),
    ('block128', 'block', 128, 128.0),
]


def step1_rate(kind, param, sigma, M, seed):
    rng = np.random.default_rng(seed)
    n = L_GRID*L_GRID
    hits = {'甲': 0, '乙': 0, '丙': 0}
    for cand in ['甲', '乙', '丙']:
        for _ in range(M):
            tv = gen_tv(rng, cand)
            order0 = np.argsort(tv)
            if kind == 'iid':
                seq = rng.normal(0.0, sigma, size=n)
            elif kind == 'ar':
                seq = ar1_seq(n, sigma, param, rng)
            elif kind == 'pow':
                seq = pow_seq(n, sigma, param, rng)
            elif kind == 'block':
                seq = block_seq(n, sigma, int(param), rng)
            else:
                raise ValueError(kind)
            eps = np.empty(n)
            eps[order0] = seq
            tobs = tv + eps
            order = np.argsort(tobs)[:N_EV]
            d = DMAP[int(order[0])][order]
            dt = tobs[order] - tobs[order[0]]
            x = d - d.mean()
            y = dt - dt.mean()
            r = float(np.dot(x, y)/math.sqrt(np.dot(x, x)*float(np.dot(y, y))))
            xs = (order % L_GRID).astype(float)
            ys = (order // L_GRID).astype(float)
            mu = float(np.mean(np.sqrt(np.diff(xs)**2 + np.diff(ys)**2)))
            if math.atanh(max(-0.999999, min(0.999999, r))) > Z_C or mu < MU_C:
                hits[cand] += 1
    return dict(a=hits['甲']/M, d=hits['乙']/M, c=hits['丙']/M)


def o2_known_errors(rho):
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


def tree_err(rate, eA, eC):
    d, a, c = rate['d'], rate['a'], rate['c']
    return ((1.0 - d) + a + c + (1.0 - a)*eA + (1.0 - c)*eC)/3.0


def expected_cost(rate, eta, m2):
    d, a, c = rate['d'], rate['a'], rate['c']
    c1 = 1.0/eta
    cA = a*c1 + (1.0 - a)*m2
    cC = c*c1 + (1.0 - c)*m2
    cB = d*c1 + (1.0 - d)*m2
    return (cA + cB + cC)/3.0


def confusion(rate, eta, m2, q, eA, eC, rule, t, rho):
    d, a, c = rate['d'], rate['a'], rate['c']
    M = np.zeros((3, 3))
    M[0, 1] = a
    M[0, 2] = (1.0 - a)*eA
    M[0, 0] = 1.0 - M[0, 1] - M[0, 2]
    M[1, 1] = d
    if rule == 'zero':
        lamB = m2*256.0*(eta*P_B + q)
        pC = float(math.exp(-lamB))
    else:
        lamB = m2*256.0*(eta*P_B + q)
        pC = float(poisson.cdf(t, lamB))
    M[1, 2] = (1.0 - d)*pC
    M[1, 0] = 1.0 - M[1, 1] - M[1, 2]
    M[2, 1] = c
    M[2, 0] = (1.0 - c)*eC
    M[2, 2] = 1.0 - M[2, 1] - M[2, 0]
    return M


M_STEP = 4000
STAB = {}
print('=== Step1 谱型 x sigma 表（M=%d，观测排序）===' % M_STEP)
for fi, (name, kind, param, Lfac) in enumerate(FAMILIES):
    for sig in [10.0, 30.0]:
        r = step1_rate(kind, param, sig, M_STEP, SEED + 1000 + fi*10 + int(sig))
        r['L'] = Lfac
        r['err0'] = tree_err(r, math.exp(-9.0), 0.0)
        STAB[(name, sig)] = r
        print('  %s sig%g: d %.4f a %.4f c %.4f err0 %.4f' % (name, sig, r['d'], r['a'], r['c'], r['err0']))

# ================= J1 iid 冒烟/复现 =================
print('=== J1 iid 冒烟/复现 ===')
i10 = STAB[('iid', 10.0)]
i30 = STAB[('iid', 30.0)]
ok_j1 = (i10['d'] >= 0.97 and i10['a'] <= 0.01 and i10['c'] <= 0.01
         and 0.003 <= i10['err0'] <= 0.009
         and 0.13 <= i30['err0'] <= 0.20)
report('J1 iid：s10 d>=0.97 误报<=0.01 总误差 in[.003,.009]；s30 总误差 in[.13,.20]', ok_j1,
       's10 d %.4f a %.4f c %.4f err %.4f；s30 d %.4f err %.4f'
       % (i10['d'], i10['a'], i10['c'], i10['err0'], i30['d'], i30['err0']))

# ================= J2 谱型表 =================
print('=== J2 谱型表 ===')
ok_j2 = True
max_ar10 = max(STAB[(n, 10.0)]['err0'] for n in ['ar3', 'ar20', 'ar50', 'ar200', 'ar3000', 'pow1', 'pow15'])
ok_j2 &= (STAB[('pow1', 10.0)]['err0'] - i10['err0'] >= 0.005)
ok_j2 &= (max_ar10 >= 0.015)
ok_j2 &= (STAB[('ar3000', 30.0)]['err0'] <= 0.04
          and STAB[('block32', 30.0)]['err0'] <= 0.04
          and STAB[('block128', 30.0)]['err0'] <= 0.04)
ok_j2 &= (i30['err0'] >= 0.12)
report('J2 谱型表：s10 幂律抬高>=0.005、AR/幂律最大>=0.015；s30 AR3000/B32/B128<=0.04、iid>=0.12', ok_j2,
       's10 iid %.4f pow1 %.4f max %.4f；s30 iid %.4f ar3000 %.4f b32 %.4f b128 %.4f'
       % (i10['err0'], STAB[('pow1', 10.0)]['err0'], max_ar10,
          i30['err0'], STAB[('ar3000', 30.0)]['err0'],
          STAB[('block32', 30.0)]['err0'], STAB[('block128', 30.0)]['err0']))

# ================= J3 L 排序反例 =================
print('=== J3 L 排序反例（sigma=30）===')
e_b128 = STAB[('block128', 30.0)]['err0']
e_ar20 = STAB[('ar20', 30.0)]['err0']
e_ar50 = STAB[('ar50', 30.0)]['err0']
e_pow1 = STAB[('pow1', 30.0)]['err0']
ok_j3 = (e_b128 <= e_ar20 - 0.08 and e_ar50 <= e_pow1 - 0.03)
report('J3 L 非单调：block128(L128) <= AR20(L40)-0.08；AR50(L100) <= pow1(L21.7)-0.03', ok_j3,
       'block128 %.4f 对 AR20 %.4f；AR50 %.4f 对 pow1 %.4f'
       % (e_b128, e_ar20, e_ar50, e_pow1))

# ================= J4 误差主导项 =================
print('=== J4 误差主导项 ===')
ok_j4 = True
min_share = 1.0
for name, kind, param, Lfac in FAMILIES:
    for sig in [10.0, 30.0]:
        r = STAB[(name, sig)]
        e1 = ((1.0 - r['d']) + r['a'] + r['c'])/3.0
        share = e1/r['err0']
        min_share = min(min_share, share)
        ok_j4 &= (share >= 0.85)
report('J4 Step1 误差贡献占 20 格总误差 >=0.85', ok_j4,
       '最小占比 %.4f（20 格）' % min_share)

# ================= J5 已知 q x 谱型 =================
print('=== J5 已知 q x 谱型（s10，rho=0/0.5/1/5）===')
SEL10 = ['iid', 'ar20', 'ar50', 'ar200', 'pow1', 'block128']
RHOK = [0.0, 0.5, 1.0, 5.0]
J5 = {}
ok_j5 = True
max_add = 0.0
for name in SEL10:
    r = STAB[(name, 10.0)]
    base = r['err0']
    for rho in RHOK:
        eA, eC, t = o2_known_errors(rho)
        err = tree_err(r, eA, eC)
        J5[(name, rho)] = dict(err=err, eA=eA, eC=eC)
        if rho > 0:
            max_add = max(max_add, err - base)
ok_j5 &= (max_add <= 0.012)
ok_j5 &= (J5[('iid', 5.0)]['err'] <= 0.02 and J5[('block128', 5.0)]['err'] <= 0.023)
ok_j5 &= (J5[('ar20', 5.0)]['err'] >= 0.022 and J5[('pow1', 5.0)]['err'] >= 0.022)
report('J5 已知 q：抬升<=0.012；rho5 时 iid<=0.02、block<=0.023、AR20/pow>=0.022', ok_j5,
       'max_add %.4f；rho5: iid %.4f ar20 %.4f pow1 %.4f block128 %.4f'
       % (max_add, J5[('iid', 5.0)]['err'], J5[('ar20', 5.0)]['err'],
          J5[('pow1', 5.0)]['err'], J5[('block128', 5.0)]['err']))

# ================= J6 未知 q 的 2% 阈值 =================
print('=== J6 未知 q 的 2% 阈值 ===')
SEL6 = ['iid', 'ar20', 'ar50', 'ar200', 'pow1', 'block128']
RHO_STAR = {}
for name in SEL6:
    r = STAB[(name, 10.0)]
    e0 = r['err0']
    if e0 >= 0.02:
        RHO_STAR[name] = 0.0
        continue
    lo, hi = 0.0, 0.02
    for _ in range(50):
        mid = 0.5*(lo + hi)
        eA = math.exp(-9.0*(1.0 + mid))
        eC = 1.0 - math.exp(-9.0*mid)
        if tree_err(r, eA, eC) < 0.02:
            lo = mid
        else:
            hi = mid
    RHO_STAR[name] = 0.5*(lo + hi)
ok_j6 = (0.003 <= RHO_STAR['iid'] <= 0.006
         and 0.0 <= RHO_STAR['ar20'] <= 0.0015
         and RHO_STAR['iid'] - RHO_STAR['ar20'] >= 0.002
         and 0.001 <= RHO_STAR['pow1'] <= 0.003
         and RHO_STAR['iid'] - RHO_STAR['pow1'] >= 0.002
         and 0.003 <= RHO_STAR['block128'] <= 0.006)
report('J6 未知 q 2% 阈值：iid/block in[.003,.006]、AR20 in[0,.0015]、pow in[.001,.003] 且均比 iid 小>=.002', ok_j6,
       'iid %.4f ar20 %.4f ar50 %.4f ar200 %.4f pow1 %.4f block128 %.4f'
       % (RHO_STAR['iid'], RHO_STAR['ar20'], RHO_STAR['ar50'],
          RHO_STAR['ar200'], RHO_STAR['pow1'], RHO_STAR['block128']))

# ================= J7 三维网格 =================
print('=== J7 三维网格（六谱型 x eta x 已知 rho）===')
ETAS = [1.0, 0.5, 0.1]
RHOS3 = [0.0, 0.5, 2.0]
SEL3 = ['iid', 'ar20', 'ar50', 'ar200', 'pow1', 'block128']
J7 = {}
ok_j7 = True
for name in SEL3:
    r = STAB[(name, 10.0)]
    for rho in RHOS3:
        eA, eC, t = o2_known_errors(rho)
        err_ref = tree_err(r, eA, eC)
        for eta in ETAS:
            m2 = M2_0*(1.0 + 2.0*rho)/eta
            err = tree_err(r, eA, eC)
            cost = expected_cost(r, eta, m2)
            J7[(name, rho, eta)] = dict(err=err, m2=m2, expected=cost)
            ok_j7 &= (abs(err - err_ref) <= 1e-12)
            if abs(eta - 1.0) > 1e-12:
                ok_j7 &= (abs(J7[(name, rho, eta)]['expected'] - J7[(name, rho, 1.0)]['expected']/eta) <= 1e-6)
        ok_j7 &= (tree_err(r, eA, eC) >= J7[(name, 0.0, 1.0)]['err'] - 1e-12)
report('J7 三维网格：误差与 eta 无关、期望按 1/eta 缩放、误差随 rho 不降', ok_j7,
       'iid rho.5: eta1 %.4f eta.5 %.4f 期望 %.2f/%.2f；ar20 rho.5 eta1 误差 %.4f 期望 %.2f'
       % (J7[('iid', 0.5, 1.0)]['err'], J7[('iid', 0.5, 0.5)]['err'],
          J7[('iid', 0.5, 1.0)]['expected'], J7[('iid', 0.5, 0.5)]['expected'],
          J7[('ar20', 0.5, 1.0)]['err'], J7[('ar20', 0.5, 1.0)]['expected']))

# ================= J8 四个三维情形混淆矩阵 =================
print('=== J8 四个三维情形 3x3 矩阵 ===')
SC = [
    ('T1_iid_s10_k.5_e.5', 'iid', 10.0, 1.0/2.0, 0.5, 'known'),
    ('T2_ar20_s10_k.5_e1', 'ar20', 10.0, 1.0, 0.5, 'known'),
    ('T3_pow1_s10_u.002_e1', 'pow1', 10.0, 1.0, 0.002, 'unknown'),
    ('T4_ar200_s30_k1_e.5', 'ar200', 30.0, 1.0/2.0, 1.0, 'known'),
]
J8 = {}
ok_j8 = True
for name, fam, sig, eta, rho, mode in SC:
    r = STAB[(fam, sig)]
    if mode == 'known':
        eA, eC, t = o2_known_errors(rho)
        m2 = M2_0*(1.0 + 2.0*rho)/eta
        q = rho*eta*P_W
        rule = 'known'
    else:
        eA = math.exp(-9.0*(1.0 + rho)); eC = 1.0 - math.exp(-9.0*rho)
        m2 = M2_0/eta
        q = rho*eta*P_W
        t = 0
        rule = 'zero'
    M = confusion(r, eta, m2, q, eA, eC, rule, t, rho)
    err = tree_err(r, eA, eC)
    J8[name] = dict(err=err, expected=expected_cost(r, eta, m2), conf=M.tolist(),
                    M2=m2, eA=eA, eC=eC)
    ok_j8 &= all(abs(M[i].sum() - 1.0) <= 1e-12 for i in range(3))
    ok_j8 &= (abs((3.0 - np.trace(M))/3.0 - err) <= 1e-12)
ok_j8 &= (0.012 <= J8['T1_iid_s10_k.5_e.5']['err'] <= 0.025
          and J8['T2_ar20_s10_k.5_e1']['err'] >= 0.025
          and J8['T4_ar200_s30_k1_e.5']['err'] >= 0.05)
report('J8 四情形矩阵：行和=1、总误差一致、T1 in[.012,.025]、T2>=.025、T4>=.05', ok_j8,
       'T1 %.4f；T2 %.4f；T3 %.4f；T4 %.4f'
       % (J8['T1_iid_s10_k.5_e.5']['err'], J8['T2_ar20_s10_k.5_e1']['err'],
          J8['T3_pow1_s10_u.002_e1']['err'], J8['T4_ar200_s30_k1_e.5']['err']))

# ---------------- 汇总 ----------------
print('=== 汇总 ===')
n_pass = sum(1 for _, ok, _ in RESULTS if ok)
print('%d/%d 通过' % (n_pass, len(RESULTS)))

out = {
    'families': [f[0] for f in FAMILIES],
    'STAB': {'%s_%g' % k: {kk: vv for kk, vv in v.items()} for k, v in STAB.items()},
    'rho_star': RHO_STAR,
    'J5': {'%s_%g' % k: v for k, v in J5.items()},
    'J7': {'%s_%g_%g' % k: v for k, v in J7.items()},
    'J8': J8,
    'M_STEP': M_STEP,
}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_p2184_results.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# ---------------- 图 ----------------
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
names = [f[0] for f in FAMILIES]
x = np.arange(len(names))
w = 0.38
ax = axes[0, 0]
ax.bar(x-w/2, [STAB[(n, 10.0)]['err0'] for n in names], w, label='sigma=10')
ax.bar(x+w/2, [STAB[(n, 30.0)]['err0'] for n in names], w, label='sigma=30')
ax.axhline(0.02, color='gray', ls='--', label='2% 线')
ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, fontsize=7)
ax.set_ylabel('总误分类（q=0, eta=1）')
ax.set_title('(a) 十谱型两抖动档整树误分类')
ax.legend(fontsize=7)

ax = axes[0, 1]
Ls = [STAB[(n, 30.0)]['L'] for n in names]
es = [STAB[(n, 30.0)]['err0'] for n in names]
ax.scatter(Ls, es)
for n, l, e in zip(names, Ls, es):
    ax.annotate(n, (l, e), fontsize=6)
ax.set_xscale('log'); ax.set_xlabel('谱峰因子 L')
ax.set_ylabel('sigma=30 总误分类')
ax.set_title('(b) L 不是观测排序误差的单调坐标')
ax.grid(alpha=0.3)

ax = axes[1, 0]
for name in SEL6:
    rs = [RHO_STAR[name]]
    ax.plot([0], [STAB[(name, 10.0)]['err0']], 'o', label=name)
xs = np.linspace(0, 0.006, 100)
for name in SEL6:
    r = STAB[(name, 10.0)]
    errs = []
    for rho in xs:
        eA = math.exp(-9*(1+rho)); eC = 1 - math.exp(-9*rho)
        errs.append(tree_err(r, eA, eC))
    ax.plot(xs, errs, label=name)
ax.axhline(0.02, color='gray', ls='--')
ax.set_xlabel('rho = q/(eta p_w)'); ax.set_ylabel('总误分类')
ax.set_title('(c) 未知背景零事件：各谱型的 2% 阈值')
ax.legend(fontsize=6); ax.grid(alpha=0.3)

ax = axes[1, 1]
for name in SEL3:
    rhos = [0.0, 0.5, 2.0]
    ax.plot(rhos, [J7[(name, r, 1.0)]['err'] for r in rhos], 'o-', label=name)
ax.axhline(0.02, color='gray', ls='--')
ax.set_xlabel('已知背景 rho'); ax.set_ylabel('总误分类（eta=1）')
ax.set_title('(d) 已知背景下的谱型误差')
ax.legend(fontsize=6); ax.grid(alpha=0.3)

plt.tight_layout()
outfig = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'images', 'p2184_tree_spectrum_background_budget.png')
plt.savefig(outfig, dpi=150)
print('图已存：' + outfig)
