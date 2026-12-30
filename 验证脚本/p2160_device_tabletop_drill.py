# -*- coding: utf-8 -*-
r"""p2160_device_tabletop_drill.py

判据第 2160 号：P4-6 判决侧装置对表的合成演练台（O1/O3 判别力、门槛口径审计与非理想性偏置）。

定位：把第 1815、1835、1839 号的判决侧门槛放到合成装置记录上跑一遍——
每个装置记录由「时刻戳 + 落点位置」组成，三候选按第 1835 号生成器生成，
加测量层非理想性（时间噪声、时间戳量化、空间相关读出延迟），检验门槛是否可执行。

先立后判（判据、期望、容差）：
  J1 冒烟复现：1815 D1（乙 r>0.999、甲/丙中位 |r|<0.1，L=16、200 实现）；
     1835 S1/S2（L=16 相对差 甲乙 0.222、乙丙 0.254，容差 0.005；
     相邻间距均值 甲 7.92、乙 6.16，容差 0.005）。
  J2 O1 单次测量判别力（新表）：每次测量 200 事件、单样本阈值
     z_c=3/sqrt(N_ev-3)（r_c=0.2105），三候选 x 五档 sigma_t，
     500 次独立测量。期望：乙检出率随 sigma_t 单调不增；sigma_t<=10 四档
     检出率 >=0.95；sigma_t=30 档检出率在 [0.70, 0.90]；甲/丙各档误报率 <=0.01。
  J3 O1 旧门槛 N* 的口径审计（事件数读法判否）：
     (a) 按 1815 表头「独立事件数 N*」读法（sigma=3,10,30 对应 N*=9,35,223），
         双样本 Fisher z 检验的实测功效：sigma=3 与 10 两档 <0.20（名义 0.5），
         判否该读法；sigma=30 档在 [0.35, 0.70]。
     (b) 机制：前 N 事件的距离方差 Var(d|N) 随 N 严格增；N=9 时
         a^2 Var(d) < 3（全 200 的 5% 以下），闭式 r_closed(N=9, sigma=3)<0.60。
     (c) 按 1839 号「独立测量次数」口径重算：M* = 18/[(N_ev-3) z(r_sigma)^2]，
         sigma<=10 四档 M*<1（单次即可），sigma=30 档 M* in [0.5, 2]；
         三次独立测量多数决检出率 >=0.85。
  J4 时间戳量化：Delta_q 使 sigma_q=Delta_q/sqrt(12) 取 1, 3, 10 拍；
     sigma_q<=3 两档实测 r 与闭式 r(sigma_q) 相对偏差 <5%；
     sigma_q=10 档实测高于闭式 >=0.10（闭式按方差等效为保守上界）。
  J5 空间相关读出延迟（伪造乙签名的装置伪影）：给甲 dt 加 b*d，
     b 网格 0 至 10 拍/格、3000 实现/档。期望：b=0 误报 <=0.005；
     误报随 b 单调增；b=5 时误报 >=0.90；误报 <=0.005 的最大格点 b*<2 拍/格。
  J6 三候选整链混淆矩阵（O1+O3 两读数、最近质心分类）：
     乙类召回 >=0.95；甲->丙 与 丙->甲 的混淆率 >=0.40；总体准确率 <=0.85。
  J7 阈值随样本量的标定：甲候选、N_ev=50/100/200 三档、各 12000 实现。
     自适应阈值 z_c=3/sqrt(N_ev-3)：N_ev>=100 两档误报 <=0.005；
     N_ev=50 档误报 >2.5 倍名义 3sigma 值（0.00135，名义失准）；固定阈值
     r_c=0.2105 的误报在 N_ev=50 档 >0.05，且三档 max/min >10（阈值必须随事件数走）。

可逆性等级：判据稳健（闭式对照、既有读数复现、三档扫描与恒真对照；
判否针对的是 N* 数表的可执行性，不是乙签名的可判别性）。

边界：模型单位、L=16、候选实现沿用第 1835 号；不含相关噪声（第 1839 号 S4
登记为条件输入）、不含位置分辨误差（第 1835 号 T5 已做）、不含逐站死时间
（模型每站每测量至多一次触发，死时间在事件层无作用）。真实装置对照不在本轮。
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ---------------- 常量（逐字沿用第 1815/1835 号） ----------------
SEED = 20261226
GAMMA_NUC = 1e-2
W_NUC = 3.0
V_PROP = 1.0
A_SLOPE = W_NUC/V_PROP
P_RATE = 0.05
GAMMA_MM = 1e-2
GAMMA_COH = (P_RATE + P_RATE**2)*GAMMA_MM/np.sqrt(2.0)
COH_THRESH = 0.5
T_WIN = (1.0/COH_THRESH**2 - 1.0)/(2.0*GAMMA_COH)
L = 16
N_EV = 200
IX, IY = np.meshgrid(np.arange(L), np.arange(L), indexing='ij')

RESULTS = []


def report(tag, ok, detail=''):
    RESULTS.append((tag, bool(ok), detail))
    print(('[PASS] ' if ok else '[FAIL] ') + tag + '  ' + detail)


def dmap(center):
    """中心为矩阵索引 center 的格点到全格的欧氏距离（与 1815 dmap 同向）。"""
    sx, sy = center // L, center % L
    return np.sqrt((IX-sx)**2 + (IY-sy)**2).ravel()


def z_of(r):
    r = float(np.clip(r, -0.999999, 0.999999))
    return np.arctanh(r)


# ---------------- 候选生成器（逐字沿用第 1835 号） ----------------
def cand_jia(Lc, n_impl, rng):
    return rng.exponential(1.0/GAMMA_NUC, size=(n_impl, Lc*Lc))


def cand_yi(Lc, n_impl, rng):
    ix, iy = np.meshgrid(np.arange(Lc), np.arange(Lc), indexing='ij')
    out = np.zeros((n_impl, Lc*Lc))
    t_lat = W_NUC/V_PROP
    for m in range(n_impl):
        seed_pt = rng.integers(0, Lc*Lc)
        sx, sy = seed_pt % Lc, seed_pt // Lc
        d2 = (ix-sx)**2 + (iy-sy)**2
        t0 = rng.exponential(1.0/GAMMA_NUC)
        out[m] = (t0 + t_lat*np.sqrt(d2)).ravel()
    return out


def cand_bing(Lc, n_impl, rng):
    return T_WIN + rng.exponential(1.0/GAMMA_NUC, size=(n_impl, Lc*Lc))


CAND_FNS = [('甲', cand_jia), ('乙', cand_yi), ('丙', cand_bing)]


def spacing_mean_single(tf, Lc, n_ev=200):
    """第 536/1835 号口径：只取第一实现前 n_ev 个事件的相邻间距均值。"""
    tv = tf[0]
    order = np.argsort(tv)[:n_ev]
    xs = (order % Lc).astype(float)
    ys = (order // Lc).astype(float)
    d = np.sqrt(np.diff(xs)**2 + np.diff(ys)**2)
    return float(np.mean(d))


def spacing_per_impl(tf, Lc, n_ev=200):
    """跨实现口径：每实现各自的相邻间距均值。"""
    out = np.empty(tf.shape[0])
    for m in range(tf.shape[0]):
        order = np.argsort(tf[m])[:n_ev]
        xs = (order % Lc).astype(float)
        ys = (order // Lc).astype(float)
        out[m] = np.mean(np.sqrt(np.diff(xs)**2 + np.diff(ys)**2))
    return out


# ================= J1 冒烟：复现第 1835 号 S1/S2 =================
print('=== J1 冒烟（既有读数复现）===')
rng_536 = np.random.default_rng(20261002)
s1_means = {}
for name, fn in CAND_FNS:
    for Lc in [8, 16, 32]:
        tf = fn(Lc, 400, rng_536)
        s1_means[(name, Lc)] = spacing_mean_single(tf, Lc)
rel_ab16 = abs(s1_means[('甲', 16)] - s1_means[('乙', 16)])/max(s1_means[('甲', 16)], s1_means[('乙', 16)])
rel_bc16 = abs(s1_means[('乙', 16)] - s1_means[('丙', 16)])/max(s1_means[('乙', 16)], s1_means[('丙', 16)])
ok_j1b = (abs(rel_ab16 - 0.222) <= 0.005 and abs(rel_bc16 - 0.254) <= 0.005
          and abs(s1_means[('甲', 16)] - 7.92) <= 0.005
          and abs(s1_means[('乙', 16)] - 6.16) <= 0.005)
report('J1b 复现第1835号 S1/S2（L=16相对差与间距均值）', ok_j1b,
       'relAB %.3f（exp 0.222）、relBC %.3f（exp 0.254）、甲 %.2f、乙 %.2f'
       % (rel_ab16, rel_bc16, s1_means[('甲', 16)], s1_means[('乙', 16)]))


def r_1815_yi(Lc, rng, n_impl=200, n_ev=N_EV):
    ix, iy = np.meshgrid(np.arange(Lc), np.arange(Lc), indexing='ij')
    vals = []
    for _ in range(n_impl):
        seed_pt = rng.integers(0, Lc*Lc)
        sx, sy = seed_pt % Lc, seed_pt // Lc
        t0 = rng.exponential(1.0/GAMMA_NUC)
        tv = (t0 + A_SLOPE*np.sqrt((ix-sx)**2 + (iy-sy)**2)).ravel()
        order = np.argsort(tv)[:n_ev]
        d = dmap(int(order[0]))[order]
        dt = tv[order] - tv[order[0]]
        vals.append(np.corrcoef(d, dt)[0, 1] if np.ptp(d) > 0 else 0.0)
    return float(np.median(vals))


def r_1815_indep(Lc, rng, n_impl=200, n_ev=N_EV):
    vals = []
    for _ in range(n_impl):
        tv = rng.exponential(1.0/GAMMA_NUC, size=Lc*Lc)
        order = np.argsort(tv)[:n_ev]
        d = dmap(int(order[0]))[order]
        dt = tv[order] - tv[order[0]]
        vals.append(abs(np.corrcoef(d, dt)[0, 1]) if np.ptp(d) > 0 else 0.0)
    return float(np.median(vals))


r_yi0 = r_1815_yi(16, np.random.default_rng(20261112+1))
r_ind0 = r_1815_indep(16, np.random.default_rng(20261112+2))
ok_j1a = r_yi0 > 0.999 and r_ind0 < 0.1
report('J1a 复现第1815号 D1（零噪声乙 r>0.999、甲/丙中位 |r|<0.1）', ok_j1a,
       '乙 %.6f、甲/丙 %.4f' % (r_yi0, r_ind0))

# 通用逐实现采样（用于 J2 之后）
def gen_one(cand, rng):
    if cand == '甲':
        return rng.exponential(1.0/GAMMA_NUC, size=L*L)
    if cand == '丙':
        return T_WIN + rng.exponential(1.0/GAMMA_NUC, size=L*L)
    sp = rng.integers(0, L*L)
    sx, sy = sp % L, sp // L
    t0 = rng.exponential(1.0/GAMMA_NUC)
    return (t0 + A_SLOPE*np.sqrt((IX-sx)**2 + (IY-sy)**2)).ravel()


def sample_r(cand, n_ev, rng, sigma=0.0, quant=0.0, delay_b=0.0):
    tv = gen_one(cand, rng)
    order = np.argsort(tv)[:n_ev]
    d = dmap(int(order[0]))[order]
    dt = tv[order] - tv[order[0]]
    if delay_b != 0.0:
        dt = dt + delay_b*d
    if sigma > 0:
        dt = dt + rng.normal(0, sigma, size=dt.shape)
    if quant > 0:
        dt = quant*np.round(dt/quant)
    if np.ptp(d) == 0 or np.ptp(dt) == 0:
        return 0.0
    return float(np.corrcoef(d, dt)[0, 1])


# ================= J2 O1 单次测量判别力 =================
print('=== J2 O1 单次测量判别力 ===')
SIGMAS = [0.0, 1.0, 3.0, 10.0, 30.0]
Z_C = 3.0/np.sqrt(N_EV-3.0)
R_C = float(np.tanh(Z_C))
M_J2 = 500
j2 = {}
for cand in ['甲', '乙', '丙']:
    rng = np.random.default_rng(SEED + 100 + {'甲': 1, '乙': 2, '丙': 3}[cand])
    for s in SIGMAS:
        rs = np.array([sample_r(cand, N_EV, rng, sigma=s) for _ in range(M_J2)])
        j2[(cand, s)] = (float(np.mean(np.arctanh(np.clip(rs, -0.999999, 0.999999)) > Z_C)),
                         float(np.mean(rs)))
det_b = [j2[('乙', s)][0] for s in SIGMAS]
fp_a = [j2[('甲', s)][0] for s in SIGMAS]
fp_c = [j2[('丙', s)][0] for s in SIGMAS]
mono = all(det_b[i] >= det_b[i+1] - 1e-9 for i in range(len(SIGMAS)-1))
ok_j2 = (mono and all(x >= 0.95 for x in det_b[:4]) and 0.70 <= det_b[4] <= 0.90
         and max(fp_a) <= 0.01 and max(fp_c) <= 0.01)
report('J2 O1 单次测量判别力（200 事件、z_c=3/sqrt(N_ev-3)）', ok_j2,
       '乙检出率 ' + ', '.join('%.3f' % x for x in det_b)
       + '；甲误报 ' + ', '.join('%.4f' % x for x in fp_a)
       + '；丙误报 ' + ', '.join('%.4f' % x for x in fp_c)
       + '；r_c=%.4f' % R_C)

# ================= J3 O1 旧门槛 N* 的口径审计 =================
print('=== J3 O1 门槛口径审计 ===')
# (a) 事件数读法：双样本 Fisher z 检验在 N=N* 下的实测功效
NSTAR = {3.0: 9, 10.0: 35, 30.0: 223}
M_J3 = 400
j3_power = {}
for s, ns in NSTAR.items():
    rng = np.random.default_rng(SEED + 200 + int(s))
    cnt = 0
    for _ in range(M_J3):
        ry = sample_r('乙', ns, rng, sigma=s)
        rj = sample_r('甲', ns, rng, sigma=s)
        se = np.sqrt(2.0/(ns-3.0))
        if z_of(ry) - z_of(rj) > 3.0*se:
            cnt += 1
    j3_power[s] = cnt/M_J3
ok_j3a = j3_power[3.0] < 0.20 and j3_power[10.0] < 0.20 and 0.35 <= j3_power[30.0] <= 0.70
report('J3a 事件数读法下 N* 门槛功效（名义 0.5，sigma=3/10 判否）', ok_j3a,
       'sigma=3 N=9 功效 %.3f；sigma=10 N=35 功效 %.3f；sigma=30 N=223 功效 %.3f'
       % (j3_power[3.0], j3_power[10.0], j3_power[30.0]))

# (b) 机制：前 N 事件的距离方差与 N 相关闭式
rng = np.random.default_rng(SEED + 250)
vd_by_N = {}
for n in [5, 9, 35, 100, 200]:
    vs = []
    for _ in range(300):
        tv = gen_one('乙', rng)
        order = np.argsort(tv)[:n]
        d = dmap(int(order[0]))[order]
        vs.append(float(np.var(d)))
    vd_by_N[n] = float(np.mean(vs))
seq = [vd_by_N[n] for n in [5, 9, 35, 100, 200]]
ok_j3b = (all(seq[i] < seq[i+1] for i in range(len(seq)-1))
          and A_SLOPE**2*vd_by_N[9] < 3.0
          and 1.0/np.sqrt(1.0 + 9.0/(A_SLOPE**2*vd_by_N[9])) < 0.60)
report('J3b 机制：前 N 事件距离方差随 N 严格增、N=9 的 a^2Var(d)<3', ok_j3b,
       'a^2Var(d): ' + ', '.join('N%d %.2f' % (n, A_SLOPE**2*vd_by_N[n]) for n in [5, 9, 35, 100, 200])
       + '；r_closed(N=9,sigma=3)=%.3f' % (1.0/np.sqrt(1.0 + 9.0/(A_SLOPE**2*vd_by_N[9]))))

# (c) 测量次数口径重算与三次多数决
vd200 = vd_by_N[200]  # J3b 实测的 N=200 格点距离方差
r_closed = {s: 1.0/np.sqrt(1.0 + s**2/(A_SLOPE**2*vd200)) for s in [1.0, 3.0, 10.0, 30.0]}
Mstar = {s: 18.0/((N_EV-3.0)*z_of(r_closed[s])**2) for s in [1.0, 3.0, 10.0, 30.0]}
rng = np.random.default_rng(SEED + 300)
M_MV = 400
cnt_mv = 0
for _ in range(M_MV):
    votes = sum(1 for _ in range(3) if sample_r('乙', N_EV, rng, sigma=30.0) > R_C)
    if votes >= 2:
        cnt_mv += 1
p_mv = cnt_mv/M_MV
ok_j3c = (Mstar[10.0] < 1.0 and 0.5 <= Mstar[30.0] <= 2.0 and p_mv >= 0.85)
report('J3c 测量次数口径重算 M*（sigma<=10 单次即可）与三次多数决', ok_j3c,
       'M*: sigma=1 %.3f、3 %.3f、10 %.3f、30 %.2f；sigma=30 三次多数决 %.3f'
       % (Mstar[1.0], Mstar[3.0], Mstar[10.0], Mstar[30.0], p_mv))

# ================= J4 时间戳量化 =================
print('=== J4 时间戳量化 ===')
j4 = {}
for sq in [1.0, 3.0, 10.0]:
    dq = sq*np.sqrt(12.0)
    rng = np.random.default_rng(SEED + 400 + int(sq))
    rs = np.array([sample_r('乙', N_EV, rng, quant=dq) for _ in range(400)])
    rc = 1.0/np.sqrt(1.0 + sq**2/(A_SLOPE**2*vd200))
    j4[sq] = (float(np.mean(rs)), rc)
rel4 = {sq: abs(j4[sq][0]-j4[sq][1])/j4[sq][1] for sq in j4}
ok_j4 = (rel4[1.0] < 0.05 and rel4[3.0] < 0.05 and (j4[10.0][0]-j4[10.0][1]) >= 0.10)
report('J4 时间戳量化：sigma_q<=3 闭式 5% 内、sigma_q=10 闭式保守', ok_j4,
       'sigma_q=1 %.4f(闭式 %.4f)、3 %.4f(%.4f)、10 %.4f(%.4f)'
       % (j4[1.0][0], j4[1.0][1], j4[3.0][0], j4[3.0][1], j4[10.0][0], j4[10.0][1]))

# ================= J5 空间相关读出延迟 =================
print('=== J5 空间相关读出延迟 ===')
B_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0, 10.0]
M_J5 = 3000
j5 = {}
for b in B_GRID:
    rng = np.random.default_rng(SEED + 500 + int(b*100))
    rs = np.array([sample_r('甲', N_EV, rng, delay_b=b) for _ in range(M_J5)])
    j5[b] = float(np.mean(np.arctanh(np.clip(rs, -0.999999, 0.999999)) > Z_C))
mono5 = all(j5[B_GRID[i]] <= j5[B_GRID[i+1]] + 1e-9 for i in range(len(B_GRID)-1))
b_star = max([b for b in B_GRID if j5[b] <= 0.005])
ok_j5 = (j5[0.0] <= 0.005 and mono5 and j5[5.0] >= 0.90 and b_star < 2.0)
report('J5 空间相关读出延迟 b*d：b=0 误报<=0.5%、b=5 误报>=90%、容限 b*<2 拍/格', ok_j5,
       '误报率 ' + ', '.join('b%.2g:%.4f' % (b, j5[b]) for b in B_GRID) + '；b*=%s 拍/格' % b_star)

# ================= J6 三候选整链混淆矩阵 =================
print('=== J6 三候选整链混淆矩阵（O1+O3）===')
def feat_once(cand, rng):
    tv = gen_one(cand, rng)
    order = np.argsort(tv)[:N_EV]
    d = dmap(int(order[0]))[order]
    dt = tv[order] - tv[order[0]]
    r = float(np.corrcoef(d, dt)[0, 1]) if np.ptp(d) > 0 and np.ptp(dt) > 0 else 0.0
    xs = (order % L).astype(float)
    ys = (order // L).astype(float)
    sp = float(np.mean(np.sqrt(np.diff(xs)**2 + np.diff(ys)**2)))
    return np.array([r, sp])


N_TR = 500
N_TE = 500
rng = np.random.default_rng(SEED + 600)
train = {c: np.array([feat_once(c, rng) for _ in range(N_TR)]) for c in ['甲', '乙', '丙']}
rng = np.random.default_rng(SEED + 700)
test = {c: np.array([feat_once(c, rng) for _ in range(N_TE)]) for c in ['甲', '乙', '丙']}
cent = {c: train[c].mean(0) for c in train}
sd = np.sqrt(np.mean([train[c].var(0, ddof=1) for c in train], axis=0))
labels = ['甲', '乙', '丙']
conf = np.zeros((3, 3), dtype=int)
for i, ctrue in enumerate(labels):
    for x in test[ctrue]:
        dists = [np.sum(((x-cent[ct])/sd)**2) for ct in labels]
        conf[i, int(np.argmin(dists))] += 1
recall_yi = conf[1, 1]/N_TE
confuse_ac = (conf[0, 2] + conf[2, 0])/N_TE
overall = float(np.trace(conf))/(3.0*N_TE)
ok_j6 = recall_yi >= 0.95 and confuse_ac >= 0.40 and overall <= 0.85
report('J6 O1+O3 两读数三分类：乙召回>=0.95、甲丙互混>=0.40、总准确<=0.85', ok_j6,
       '乙召回 %.3f；甲->丙 %d、丙->甲 %d（互混率 %.3f）；总准确 %.3f'
       % (recall_yi, conf[0, 2], conf[2, 0], confuse_ac, overall))

# ================= J7 阈值随样本量的标定 =================
print('=== J7 阈值随样本量标定（甲候选）===')
J7_N = [50, 100, 200]
M_J7 = 12000
j7 = {}
for nev in J7_N:
    rng = np.random.default_rng(SEED + 800 + nev)
    zc = 3.0/np.sqrt(nev-3.0)
    over_a = 0
    over_f = 0
    for _ in range(M_J7):
        r = sample_r('甲', nev, rng)
        if z_of(r) > zc:
            over_a += 1
        if r > R_C:
            over_f += 1
    j7[nev] = (over_a/M_J7, over_f/M_J7)
ad = [j7[n][0] for n in J7_N]
fx = [j7[n][1] for n in J7_N]
ok_j7 = (max(ad[1], ad[2]) <= 0.005 and ad[0] > 2.5*0.00135 and fx[0] > 0.05
         and max(fx)/max(min(fx), 1e-9) > 10)
report('J7 自适应阈值在 N_ev>=100 达 3sigma 名义、N_ev=50 失准；固定阈值必须随样本量走', ok_j7,
       '自适应误报 ' + ', '.join('N%d %.4f' % (n, v) for n, v in zip(J7_N, ad))
       + '；固定 r_c=0.2105 误报 ' + ', '.join('N%d %.4f' % (n, v) for n, v in zip(J7_N, fx)))

# ---------------- 汇总 ----------------
print('=== 汇总 ===')
n_pass = sum(1 for _, ok, _ in RESULTS if ok)
print('%d/%d 通过' % (n_pass, len(RESULTS)))

# 结果存盘
out = {
    'J1': {'r_yi0': r_yi0, 'r_ind0': r_ind0, 'rel_ab16': rel_ab16, 'rel_bc16': rel_bc16,
           'sp_means16': [s1_means[('甲', 16)], s1_means[('乙', 16)], s1_means[('丙', 16)]]},
    'J2': {'sigmas': SIGMAS, 'det_yi': det_b, 'fp_jia': fp_a, 'fp_bing': fp_c, 'r_c': R_C},
    'J3': {'power_events': {str(k): v for k, v in j3_power.items()},
           'vd_by_N': {str(k): v for k, v in vd_by_N.items()},
           'r_closed': {str(k): v for k, v in r_closed.items()},
           'Mstar': {str(k): v for k, v in Mstar.items()}, 'p_majority3': p_mv},
    'J4': {str(k): v for k, v in j4.items()},
    'J5': {'b_grid': B_GRID, 'fp': {str(k): v for k, v in j5.items()}, 'b_star': b_star},
    'J6': {'confusion': conf.tolist(), 'recall_yi': recall_yi, 'confuse_ac': confuse_ac, 'overall': overall},
    'J7': {'N': J7_N, 'adaptive_fp': ad, 'fixed_fp': fx},
}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_p2160_results.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# ---------------- 出图（2x3 六面板） ----------------
fig, axes = plt.subplots(2, 3, figsize=(16, 9))

ax = axes[0, 0]
ax.plot(SIGMAS, det_b, 'o-', color='#54A24B', label='乙 检出率')
ax.plot(SIGMAS, fp_a, 's--', color='#4C78A8', label='甲 误报率')
ax.plot(SIGMAS, fp_c, '^--', color='#E45756', label='丙 误报率')
ax.axhline(0.95, color='gray', ls=':', lw=1)
ax.set_xticks(SIGMAS)
ax.set_xticklabels(['0', '1', '3', '10', '30'])
ax.set_xlabel('时间分辨 sigma_t（拍）')
ax.set_ylabel('比例')
ax.set_title('(a) J2 O1 单次测量（200 事件）判别力')
ax.legend(fontsize=8)

ax = axes[0, 1]
ns_ = [5, 9, 35, 100, 200]
ax.plot([0, 1, 2, 3, 4], [A_SLOPE**2*vd_by_N[n] for n in ns_], 'o-', color='#4C78A8', label='a^2 Var(d|N)')
for i, n in enumerate(ns_):
    ax.annotate('N=%d' % n, (i, A_SLOPE**2*vd_by_N[n]), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=8)
ax.set_xticks([0, 1, 2, 3, 4])
ax.set_xticklabels([str(n) for n in ns_])
ax.set_xlabel('每次测量取前 N 个事件')
ax.set_ylabel('距离方差 a^2 Var(d)')
ax.set_title('(b) J3 机制：事件子样的距离方差随 N 缩小')

ax = axes[0, 2]
ax.plot([1.0, 3.0, 10.0], [j4[s][0] for s in [1.0, 3.0, 10.0]], 'o-', color='#F58518', label='量化实测')
ax.plot([1.0, 3.0, 10.0], [j4[s][1] for s in [1.0, 3.0, 10.0]], 's--', color='#F58518', alpha=0.6, label='方差等效闭式')
ax.set_xscale('log')
ax.set_xlabel('量化等效噪声 sigma_q（拍）')
ax.set_ylabel('相关系数 r')
ax.set_title('(c) J4 时间戳量化')
ax.legend(fontsize=8)

ax = axes[1, 0]
ax.plot(B_GRID, [j5[b] for b in B_GRID], 'o-', color='#E45756')
ax.axhline(0.005, color='gray', ls=':', label='0.5% 容限')
ax.axvline(b_star, color='#4C78A8', ls='--', label='b*=%.2f 拍/格' % b_star)
ax.set_xlabel('空间相关读出延迟梯度 b（拍/格）')
ax.set_ylabel('甲候选误报率')
ax.set_title('(d) J5 延迟梯度伪造乙签名')
ax.legend(fontsize=8)

ax = axes[1, 1]
im = ax.imshow(conf, cmap='Blues')
for i in range(3):
    for j in range(3):
        ax.text(j, i, str(conf[i, j]), ha='center', va='center',
                color='white' if conf[i, j] > conf.max()/2 else 'black')
ax.set_xticks(range(3)); ax.set_xticklabels(labels)
ax.set_yticks(range(3)); ax.set_yticklabels(labels)
ax.set_xlabel('判为'); ax.set_ylabel('真值')
ax.set_title('(e) J6 O1+O3 两读数三分类混淆矩阵')

ax = axes[1, 2]
ax.plot(J7_N, ad, 'o-', color='#4C78A8', label='自适应阈值')
ax.plot(J7_N, fx, 's--', color='#E45756', label='固定阈值 r_c=0.2105')
ax.axhline(0.005, color='gray', ls=':', label='0.5%')
ax.set_yscale('log')
ax.set_xlabel('每次测量事件数 N_ev')
ax.set_ylabel('甲候选误报率')
ax.set_title('(f) J7 阈值随样本量标定')
ax.legend(fontsize=8)

plt.tight_layout()
outfig = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'images', 'p2160_device_tabletop_drill.png')
plt.savefig(outfig, dpi=150)
print('图已存：' + outfig)
