# -*- coding: utf-8 -*-
r"""p2175_o1_general_spectrum_bound.py

判据第 2175 号：P4-6 判决侧 O1 一般谱检出下界——
积分相关时间与谱斜率的普适保守界。

背景：第 2160 号给白噪声单次检出率表，第 2165 号发现白噪声表对
相关噪声失效（AR(1) 非单调谷、粉红 1/f 下移），但只测了 AR 与 1/f
两族。本轮把「装置报谱」升级为普适判据：任意平稳高斯噪声谱，只要
给出谱峰因子 L（由积分相关时间 τ_int 或幂律谱斜率 β 换算），就能
给真序 O1 检出率一个保守下界。

理论设定（第 2165 号真序框架）：事件按键距首个事件的距离 d_i 排序，
先立真实时刻 t_i=t_0+a d_i（a=3），噪声 ε_i 为平稳高斯、边际方差 σ²、
协方差 Σ 满足 trΣ=Nσ² 且 λmax(Σ)≤σ² L。记 μ=a sqrt(X)、X=Σ(d_i-d̄)²，
u 为 d_c/||d_c||，W=u^T ε 为信号方向噪声，Z 为 M=span{1,d}^⊥ 内与 u
正交子空间的噪声能量（N-2 维）。W 与 Z 独立，W~N(0,V_W) 且 V_W≤σ²L，
Z=Σ λ_j χ_{1,j}² 且 tr≤Nσ²、λ_j≤σ²L。对任意 h∈(0,μ)：
  P(检出) ≥ Φ(h/(σ√L)) · [1 − min(1, exp((N/(2L))[ln(1+x)−x²/(1+x)]))]
  其中 x=κ(μ-h)²/(Nσ²)，κ=(1-r_c²)/r_c²，r_c=tanh(3/√(N−3))。
右端对 h 取最大即下界 B(μ,σ,L)。
两条谱峰因子路线：
  (i) 积分相关时间（非负自相关）：τ_int=1+2Σ_{k≥1}ρ(k)=S(0)/σ² ≥ S(ω)/σ²，
      取 L=min(N,τ_int)；AR(1) 的 τ_int=(1+ρ)/(1−ρ)，ρ=e^{-1/ξ}；
  (ii) 幂律谱 S(θ)∝|θ|^−β（θ∈[2π/N,π]，按 (1/2π)∫S dθ=σ² 归一）：
       L=min(N,M_N(β))，M_N(β)=max_θ S(θ)/σ² 有闭式（β=1 用对数式）。

判据先立（J1 至 J7）：
  J1 冒烟与真序复现（iid，M=1200）：σ=10 检出≥0.97、σ=30 in[0.73,0.88]
     （复现第 2165 号真序读数）；L=1 下界：σ=10≥0.90、σ=30 in[0.35,0.55]；
     两档实测检出≥下界−0.01（σ=10）与≥下界+0.15（σ=30）。
  J2 AR(1) 积分相关时间路线（ξ 十二档 0.1 至 3000，两档 σ，M=600）：
     24 档实测检出≥下界−0.025；σ=30 十二档裕度≥0.10；下界随 τ_int 非增；
     ξ=20（τ≈41）：B(σ=10) in[0.74,0.85]、B(σ=30) in[0.13,0.23]。
  J3 幂律谱斜率路线（β=0.5,1,1.5,2，两档 σ，M=600）：
     M_N(β) 闭式与数值积分差≤0.1%、随 β 递增（值约 5.6/21.7/55.6/101）；
     8 档实测检出≥下界−0.025；σ=30 裕度≥0.10；β=1（1/f）：
     B(σ=10) in[0.85,0.93]、B(σ=30) in[0.21,0.27]、det30≥B+0.20。
  J4 块状极端谱（b=1 至 200 十二档，σ=30，M=500，L=b）：
     全部实测检出≥下界−0.03；裕度≥0.10；b=200（全共模消去）det≥0.95
     且下界≤0.10（下界保守到不对共模噪声虚警）；b=1 复现 iid。
  J5 下界谱峰权重表（几何样本 3000，L 十档，两档 σ）：
     下界随 L 非增；B(s10,L=41) in[0.75,0.85]，B(s30,L=41) in[0.14,0.22]；
     B(s10,L=200)≥0.50，B(s30,L=200)≥0.03，B(s30,L=1) in[0.40,0.55]；
     σ=10 的 0.90/0.80 线、σ=30 的 0.25 线落在预期 L 区间。
  J6 协议稳定性与边界自检：
     h 网格 nh=200/600/1200 两档下界差≤2e-3；两独立几何样本（各 1000）
     均值差≤0.02；观测时刻排序（iid s10，M=1200）检出 in[0.90,0.99]
     且严格低于真序下界（差≥0.015）——本下界不保证观测排序，须另用第 2170 号。
  J7 阈值表（由几何样本均下界反解）：L_0.90(s10) in[15,30]、
     L_0.80(s10) in[35,50]、L_0.20(s30) in[25,40]、L_0.10(s30) in[80,120]。

可逆性等级：判据稳健（解析不等式 + 五类谱型多档 MC + 几何抽样复核；
结论只依赖 trΣ 与 λmax 两个约束，不依赖谱型参数细节）。

边界：真序 oracle 口径（与第 2165 号相同），不覆盖第 2170 号的观测排序；
噪声为平稳高斯（非高斯重尾不在射程）；下界最坏谱峰配置由 λmax 与 tr
两约束给出，松于实际 AR/1/f 读数（保守方向）；L>N 截断到 N；模型单位、
L=16、每测量 200 事件；无真实装置。
"""
import json
import math
import os
import numpy as np
from scipy.special import ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

SEED = 20261227
GAMMA_NUC = 1e-2
A_SLOPE = 3.0
L_GRID = 16
N_EV = 200
Z_C = 3.0/math.sqrt(N_EV - 3.0)
R_C = math.tanh(Z_C)
KAPPA = (1.0 - R_C*R_C)/(R_C*R_C)
IX, IY = np.meshgrid(np.arange(L_GRID), np.arange(L_GRID), indexing='ij')
DMAP = np.empty((L_GRID*L_GRID, L_GRID*L_GRID))
for _c in range(L_GRID*L_GRID):
    _cx, _cy = _c // L_GRID, _c % L_GRID
    DMAP[_c] = np.sqrt((IX - _cx)**2 + (IY - _cy)**2).ravel()

RESULTS = []


def report(tag, ok, detail=''):
    RESULTS.append((tag, bool(ok), detail))
    print(('[PASS] ' if ok else '[FAIL] ') + tag + '  ' + detail)


def gen_tv(rng):
    sp = int(rng.integers(0, L_GRID*L_GRID))
    sx, sy = sp % L_GRID, sp // L_GRID
    dseed = np.sqrt((IX - sx)**2 + (IY - sy)**2).ravel()
    t0 = rng.exponential(1.0/GAMMA_NUC)
    return t0 + A_SLOPE*dseed


def ar1(n, sigma, xi, rng):
    rho = float(np.exp(-1.0/xi))
    e = rng.normal(0.0, sigma*math.sqrt(1.0 - rho*rho), size=n)
    x = np.empty(n)
    x[0] = rng.normal(0.0, sigma)
    for i in range(1, n):
        x[i] = rho*x[i-1] + e[i]
    return x


def powlaw(n, sigma, beta, rng, fac=1):
    m = fac*n
    w = rng.normal(size=m)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(m)
    amp = np.zeros_like(f)
    amp[1:] = f[1:]**(-beta/2.0)
    d = np.fft.irfft(W*amp, m)[:n]
    sd = float(np.std(d))
    return d/sd*sigma if sd > 1e-300 else d


def block_noise(n, sigma, b, rng):
    nb = n//b
    vals = rng.normal(0.0, sigma, size=nb)
    return np.repeat(vals, b)


def tau_int_ar1(xi):
    rho = math.exp(-1.0/xi)
    return (1.0 + rho)/(1.0 - rho)


def spectral_peak_ratio(beta, n=N_EV):
    low = 2.0*math.pi/n
    if abs(beta - 1.0) < 1e-12:
        C = math.pi/math.log(math.pi/low)
    elif beta > 1.0:
        C = math.pi*(beta - 1.0)/(low**(1.0 - beta) - math.pi**(1.0 - beta))
    else:
        C = math.pi*(1.0 - beta)/(math.pi**(1.0 - beta) - low**(1.0 - beta))
    return C*low**(-beta)


def spectral_peak_ratio_num(beta, n=N_EV, ngrid=200000):
    low = 2.0*math.pi/n
    th = np.linspace(low, math.pi, ngrid)
    S = th**(-beta)
    # (1/pi) int_low^pi S dtheta = 1 normalization
    norm = float(np.trapezoid(S, th))/math.pi
    return float(S.max()/norm)


def bound_curve(mu, sigma, Lfac, nh=600):
    """对 mu 数组逐点求下界 B(mu, sigma, L)，L 截断到 N_EV。"""
    mu = np.atleast_1d(np.asarray(mu, dtype=float))
    L = min(float(Lfac), float(N_EV))
    sig2 = sigma*sigma
    hs = (np.arange(0, nh)/float(nh))[None, :]*mu[:, None]
    x = KAPPA*(mu[:, None] - hs)**2/(N_EV*sig2)
    lex = (N_EV/(2.0*L))*(np.log1p(x) - x*x/(1.0 + x))
    fac = -np.expm1(np.minimum(0.0, lex))
    vals = ndtr(hs/(sigma*math.sqrt(L)))*fac
    return vals.max(axis=1)


def bound_scalar(mu, sigma, Lfac, nh=600):
    return float(bound_curve(np.array([mu]), sigma, Lfac, nh)[0])


def run_family(kind, sigma, M, seed, param=None, nh=600):
    rng = np.random.default_rng(seed)
    mus = np.empty(M)
    hits = 0
    for i in range(M):
        tv = gen_tv(rng)
        order = np.argsort(tv)[:N_EV]
        d = DMAP[int(order[0])][order]
        x = d - d.mean()
        X = float(np.dot(x, x))
        mus[i] = A_SLOPE*math.sqrt(X)
        if kind == 'iid':
            eps = rng.normal(0.0, sigma, size=N_EV)
        elif kind == 'ar1':
            eps = ar1(N_EV, sigma, param, rng)
        elif kind == 'pow':
            eps = powlaw(N_EV, sigma, param, rng, fac=1)
        elif kind == 'block':
            eps = block_noise(N_EV, sigma, param, rng)
        else:
            raise ValueError(kind)
        t = tv[order] + eps
        dt = t - t[0]
        yc = dt - dt.mean()
        r = float(np.dot(x, yc)/math.sqrt(X*float(np.dot(yc, yc))))
        if math.atanh(max(-0.999999, min(0.999999, r))) > Z_C:
            hits += 1
    if kind == 'iid':
        Lfac = 1.0
    elif kind == 'ar1':
        Lfac = min(float(N_EV), tau_int_ar1(param))
    elif kind == 'pow':
        Lfac = min(float(N_EV), spectral_peak_ratio(param))
    else:
        Lfac = float(param)
    Bvals = bound_curve(mus_geo, sigma, Lfac, nh)
    det = hits/float(M)
    bmean = float(Bvals.mean())
    se = math.sqrt(max(det*(1.0 - det), 1e-12)/M)
    return dict(det=det, B=bmean, margin=det - bmean, se=se, L=Lfac,
                mus=mus, Bvals=Bvals)


def run_observed_iid(sigma, M, seed):
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(M):
        tv = gen_tv(rng)
        tobs = tv + rng.normal(0.0, sigma, size=tv.size)
        order = np.argsort(tobs)[:N_EV]
        d = DMAP[int(order[0])][order]
        t = tobs[order]
        dt = t - t[0]
        x = d - d.mean()
        yc = dt - dt.mean()
        X = float(np.dot(x, x))
        r = float(np.dot(x, yc)/math.sqrt(X*float(np.dot(yc, yc))))
        if math.atanh(max(-0.999999, min(0.999999, r))) > Z_C:
            hits += 1
    return hits/float(M)


# ================= 几何样本（3000 个种子）=================
rngG = np.random.default_rng(SEED+700)
mus_geo = []
for _ in range(3000):
    tv = gen_tv(rngG)
    order = np.argsort(tv)[:N_EV]
    d = DMAP[int(order[0])][order]
    x = d - d.mean()
    mus_geo.append(A_SLOPE*math.sqrt(float(np.dot(x, x))))
mus_geo = np.array(mus_geo)

# ================= J1 冒烟与真序复现 =================
print('=== J1 冒烟与真序复现（iid，M=1200）===')
r10 = run_family('iid', 10.0, 1200, SEED+1)
r30 = run_family('iid', 30.0, 1200, SEED+2)
ok_j1 = (r10['det'] >= 0.97 and 0.73 <= r30['det'] <= 0.88
         and r10['B'] >= 0.90 and 0.35 <= r30['B'] <= 0.55
         and r10['det'] >= r10['B'] - 0.01 and r30['det'] >= r30['B'] + 0.15)
report('J1 iid 复现与 L=1 下界：det10>=0.97、det30 in[0.73,0.88]；下界两档范围与裕度', ok_j1,
       'det10 %.3f B10 %.4f 裕 %.4f；det30 %.3f B30 %.4f 裕 %.4f'
       % (r10['det'], r10['B'], r10['margin'], r30['det'], r30['B'], r30['margin']))

# ================= J2 AR(1) 积分相关时间路线 =================
print('=== J2 AR(1) ξ 十二档（M=600）===')
XI = [0.1, 0.5, 1.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 300.0, 1000.0, 3000.0]
J2 = {}
ok_j2 = True
all_margins = []
min_tol_margin = 1.0
for sig in [10.0, 30.0]:
    prevB = 2.0
    for xi in XI:
        rr = run_family('ar1', sig, 600, SEED+20+int(sig*10)+int(xi*10), param=xi)
        tau = min(float(N_EV), tau_int_ar1(xi))
        J2[(sig, xi)] = dict(det=rr['det'], B=rr['B'], margin=rr['margin'], tau=tau)
        all_margins.append(rr['margin'])
        ok_j2 &= (rr['det'] >= rr['B'] - 0.025)
        if sig == 30.0:
            ok_j2 &= (rr['margin'] >= 0.10)
        ok_j2 &= (rr['B'] <= prevB + 1e-9)
        prevB = rr['B']
        min_tol_margin = min(min_tol_margin, rr['margin'])
b10 = J2[(10.0, 20.0)]['B']; b30 = J2[(30.0, 20.0)]['B']
ok_j2 &= (0.74 <= b10 <= 0.85 and 0.13 <= b30 <= 0.23)
report('J2 AR(1) 24 档：实测>=下界-0.025、σ30裕度>=0.10、下界随τ非增、ξ20下界范围', ok_j2,
       'ξ20: tau %.1f  B10 %.3f B30 %.3f det10 %.3f det30 %.3f；24档最小裕度 %.4f'
       % (J2[(10.0, 20.0)]['tau'], b10, b30, J2[(10.0, 20.0)]['det'],
          J2[(30.0, 20.0)]['det'], min_tol_margin))

# ================= J3 幂律谱斜率路线 =================
print('=== J3 幂律谱 β 四档（M=600）===')
BETAS = [0.5, 1.0, 1.5, 2.0]
J3 = {}
Mtab = {}
for beta in BETAS:
    mn = spectral_peak_ratio(beta)
    mn2 = spectral_peak_ratio_num(beta)
    Mtab[beta] = dict(closed=mn, numeric=mn2, reldiff=abs(mn - mn2)/mn)
ok_m = all(v['reldiff'] <= 1e-3 for v in Mtab.values())
ok_m &= all(Mtab[BETAS[i]]['closed'] < Mtab[BETAS[i+1]]['closed'] for i in range(len(BETAS)-1))
for sig in [10.0, 30.0]:
    for beta in BETAS:
        rr = run_family('pow', sig, 600, SEED+300+int(sig*10)+int(beta*100), param=beta)
        J3[(sig, beta)] = dict(det=rr['det'], B=rr['B'], margin=rr['margin'],
                               L=rr['L'])
ok_j3 = ok_m
min_margin3 = 1.0
for sig in [10.0, 30.0]:
    for beta in BETAS:
        v = J3[(sig, beta)]
        ok_j3 &= (v['det'] >= v['B'] - 0.025)
        if sig == 30.0:
            ok_j3 &= (v['margin'] >= 0.10)
        min_margin3 = min(min_margin3, v['margin'])
ok_j3 &= (0.85 <= J3[(10.0, 1.0)]['B'] <= 0.93
          and 0.21 <= J3[(30.0, 1.0)]['B'] <= 0.27
          and J3[(30.0, 1.0)]['det'] >= J3[(30.0, 1.0)]['B'] + 0.20)
report('J3 幂律谱：M_N 闭式/数值+四档单调；实测>=下界-0.025；1/f下界范围', ok_j3,
       'M:%s；β=1: B10 %.3f B30 %.3f det10 %.3f det30 %.3f；最小裕度 %.4f'
       % ({k: round(v['closed'], 2) for k, v in Mtab.items()},
          J3[(10.0, 1.0)]['B'], J3[(30.0, 1.0)]['B'], J3[(10.0, 1.0)]['det'],
          J3[(30.0, 1.0)]['det'], min_margin3))

# ================= J4 块状极端谱 =================
print('=== J4 块状极端谱 b 十二档（σ=30，M=500）===')
BLOCKS = [1, 2, 4, 5, 8, 10, 20, 25, 40, 50, 100, 200]
J4 = {}
ok_j4 = True
min_margin4 = 1.0
for b in BLOCKS:
    rr = run_family('block', 30.0, 500, SEED+500+b, param=b)
    J4[b] = dict(det=rr['det'], B=rr['B'], margin=rr['margin'])
    ok_j4 &= (rr['det'] >= rr['B'] - 0.03)
    ok_j4 &= (rr['margin'] >= 0.10)
    min_margin4 = min(min_margin4, rr['margin'])
ok_j4 &= (J4[200]['det'] >= 0.95 and J4[200]['B'] <= 0.10)
ok_j4 &= (abs(J4[1]['det'] - r30['det']) <= 0.06)
report('J4 块状谱：全档实测>=下界-0.03、裕度>=0.10、b=200 共模消去仍>=0.95', ok_j4,
       'b=40: det %.3f B %.3f；b=100: det %.3f B %.3f；b=200: det %.3f B %.3f；最小裕度 %.4f'
       % (J4[40]['det'], J4[40]['B'], J4[100]['det'], J4[100]['B'],
          J4[200]['det'], J4[200]['B'], min_margin4))

# ================= J5 下界谱峰权重表 =================
print('=== J5 下界谱峰权重表（几何样本 3000）===')
Lgrid = [1.0, 2.0, 5.0, 10.0, 20.0, 41.0, 80.0, 101.0, 150.0, 200.0]
J5 = {}
for sig in [10.0, 30.0]:
    vals = []
    for Lv in Lgrid:
        vals.append(float(bound_curve(mus_geo, sig, Lv, 600).mean()))
    J5[sig] = vals
ok_j5 = True
for sig in [10.0, 30.0]:
    v = J5[sig]
    ok_j5 &= all(v[i+1] <= v[i] + 1e-6 for i in range(len(v)-1))
ok_j5 &= (0.75 <= J5[10.0][5] <= 0.85 and 0.14 <= J5[30.0][5] <= 0.22
          and J5[10.0][-1] >= 0.50 and J5[30.0][-1] >= 0.03
          and 0.40 <= J5[30.0][0] <= 0.55
          and J5[10.0][4] >= 0.88 and J5[10.0][5] <= 0.85
          and J5[30.0][3] >= 0.25 and J5[30.0][4] <= 0.25)
report('J5 谱峰权重表：随 L 非增；s10/41≈0.80、s30/41≈0.18、s10/200≥0.50', ok_j5,
       's10: %s；s30: %s'
       % ([round(v, 3) for v in J5[10.0]], [round(v, 3) for v in J5[30.0]]))

# ================= J6 协议稳定性与边界自检 =================
print('=== J6 协议稳定性与观测排序边界 ===')
conv = []
for sig, Lv in [(10.0, 41.0), (30.0, 41.0)]:
    b200 = bound_scalar(123.0, sig, Lv, 200)
    b600 = bound_scalar(123.0, sig, Lv, 600)
    b1200 = bound_scalar(123.0, sig, Lv, 1200)
    conv.append(max(abs(b200-b600), abs(b600-b1200)))
ok_conv = max(conv) <= 2e-3
rngH = np.random.default_rng(SEED+800)
musA = []
for _ in range(1000):
    tv = gen_tv(rngH); order = np.argsort(tv)[:N_EV]
    d = DMAP[int(order[0])][order]; x = d - d.mean()
    musA.append(A_SLOPE*math.sqrt(float(np.dot(x, x))))
musA = np.array(musA)
musB = []
for _ in range(1000):
    tv = gen_tv(rngH); order = np.argsort(tv)[:N_EV]
    d = DMAP[int(order[0])][order]; x = d - d.mean()
    musB.append(A_SLOPE*math.sqrt(float(np.dot(x, x))))
musB = np.array(musB)
bA = float(bound_curve(musA, 30.0, 41.0, 600).mean())
bB = float(bound_curve(musB, 30.0, 41.0, 600).mean())
ok_geo = abs(bA - bB) <= 0.02
obs10 = run_observed_iid(10.0, 1200, SEED+850)
ok_obs = (0.90 <= obs10 <= 0.99 and obs10 <= r10['B'] - 0.015)
report('J6 协议稳定：h 网格收敛<=2e-3、几何样本均值差<=0.02；观测排序低于真序下界', ok_conv and ok_geo and ok_obs,
       'conv %.2e；几何均值差 %.4f；观测排序 det10 %.3f 对真序下界 %.4f（差 %+.4f）'
       % (max(conv), abs(bA-bB), obs10, r10['B'], obs10-r10['B']))

# ================= J7 阈值表 =================
print('=== J7 阈值表（几何样本下界反解 L）===')
def L_for_target(sig, target):
    lo, hi = 1.0, float(N_EV)
    for _ in range(40):
        mid = 0.5*(lo + hi)
        val = float(bound_curve(mus_geo, sig, mid, 600).mean())
        if val >= target:
            lo = mid
        else:
            hi = mid
    return 0.5*(lo + hi)


L90_10 = L_for_target(10.0, 0.90)
L80_10 = L_for_target(10.0, 0.80)
L20_30 = L_for_target(30.0, 0.20)
L10_30 = L_for_target(30.0, 0.10)
ok_j7 = (15 <= L90_10 <= 30 and 35 <= L80_10 <= 50
         and 25 <= L20_30 <= 40 and 80 <= L10_30 <= 120)
report('J7 阈值：L_0.90(s10) in[15,30]、L_0.80(s10) in[35,50]、L_0.20(s30) in[25,40]、L_0.10(s30) in[80,120]', ok_j7,
       'L90(s10) %.2f；L80(s10) %.2f；L20(s30) %.2f；L10(s30) %.2f'
       % (L90_10, L80_10, L20_30, L10_30))

# ---------------- 汇总 ----------------
print('=== 汇总 ===')
n_pass = sum(1 for _, ok, _ in RESULTS if ok)
print('%d/%d 通过' % (n_pass, len(RESULTS)))

out = {
    'J1': {'iid10': {k: v for k, v in r10.items() if k not in ('mus', 'Bvals')},
           'iid30': {k: v for k, v in r30.items() if k not in ('mus', 'Bvals')}},
    'J2': {'%g_%g' % k: v for k, v in J2.items()},
    'J3': {'M': Mtab, 'pts': {'%g_%g' % k: v for k, v in J3.items()}},
    'J4': {str(k): v for k, v in J4.items()},
    'J5': {'Lgrid': Lgrid, '10': J5[10.0], '30': J5[30.0]},
    'J6': {'conv': conv, 'bA': bA, 'bB': bB, 'obs10': obs10, 'B10': r10['B']},
    'J7': {'L90_10': L90_10, 'L80_10': L80_10, 'L20_30': L20_30, 'L10_30': L10_30},
}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_p2175_results.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# ---------------- 图 ----------------
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
ax = axes[0, 0]
ax.plot(Lgrid, J5[10.0], 'o-', label='sigma_t=10')
ax.plot(Lgrid, J5[30.0], 's-', label='sigma_t=30')
ax.set_xscale('log'); ax.set_xlabel('谱峰因子 L')
ax.set_ylabel('平均下界 B'); ax.set_title('(a) 谱峰权重表：下标定下界 vs L')
ax.legend(); ax.grid(alpha=0.3)

ax = axes[0, 1]
for sig, mk in [(10.0, 'o'), (30.0, 's')]:
    xis = np.array(XI); dets = [J2[(sig, x)]['det'] for x in XI]
    Bs = [J2[(sig, x)]['B'] for x in XI]
    ax.plot(xis, dets, mk+'-', label='det sigma=%g' % sig)
    ax.plot(xis, Bs, mk+'--', label='B sigma=%g' % sig)
ax.set_xscale('log'); ax.set_xlabel('AR(1) 相关长度 xi')
ax.set_ylabel('检出 / 下界'); ax.set_title('(b) AR(1)：实测与保守下界')
ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1, 0]
x = np.arange(len(BETAS)); w=0.35
ax.bar(x-w/2, [J3[(10.0,b)]['det'] for b in BETAS], w, label='det sigma=10')
ax.bar(x+w/2, [J3[(30.0,b)]['det'] for b in BETAS], w, label='det sigma=30')
ax.plot(x-w/2, [J3[(10.0,b)]['B'] for b in BETAS], 'k^', label='B sigma=10')
ax.plot(x+w/2, [J3[(30.0,b)]['B'] for b in BETAS], 'kv', label='B sigma=30')
ax.set_xticks(x); ax.set_xticklabels(['beta=%g'%b for b in BETAS])
ax.set_ylabel('检出率'); ax.set_title('(c) 幂律谱：实测（柱）与下界（点）')
ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1, 1]
bs = np.array(BLOCKS)
ax.plot(bs, [J4[b]['det'] for b in BLOCKS], 'o-', label='det')
ax.plot(bs, [J4[b]['B'] for b in BLOCKS], 's--', label='B')
ax.set_xscale('log'); ax.set_xlabel('块长 b（谱峰因子 L）')
ax.set_ylabel('检出 / 下界'); ax.set_title('(d) 块状极端谱：实测与下界')
ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout()
outfig = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'images', 'p2175_o1_general_spectrum_bound.png')
plt.savefig(outfig, dpi=150)
print('图已存：' + outfig)
