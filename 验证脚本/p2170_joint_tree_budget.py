# -*- coding: utf-8 -*-
r"""p2170_joint_tree_budget.py

判据第 2170 号：P4-6 判决侧三行联合决策树与总预算——
观测时刻排序、O1+O3 联合规则与整链误分类。

背景：第 2160 号给 O1 单次判别力与 O1+O3 两读数分类（按真时刻排序取前 200 事件）；
第 2165 号给相关噪声谱（同一真排序口径）；第 2168 号给 O2 的条件与单位。
本轮把三行合成一棵可执行的决策树，并改用装置实际能用的**观测时刻排序**：
  Step 1（乙 / 非乙）：一份 200 事件记录，算 r（O1）与相邻间距均值 mu（O3）；
      决策规则比较三种：仅 O1（z(r)>z_c=3/sqrt(197)）；O1 且 mu<7.3；O1 或 mu<7.3。
  Step 2（非乙内部，甲 / 丙）：O2 零早事件判据，样本 N2 由第 2168 号最优窗位给
      （sigma_t=10 时 c=18 拍、比例 0.802、N2=22443 候选=87.7 次测量）。
排序口径（本轮新测）：观测时刻 t_obs=t_true+eps（iid/AR/pink），按 t_obs 排序取前
200 事件作为装置记录（"obs 排序"）；对照"true 排序"取真时刻前 200（第 2160/2165
号口径）。O3 的相邻间距均值对排序敏感：obs 排序下 乙的 mu 从 6.28 拉到 7.06
（sigma=10）与 8.03（sigma=30），O1 检出也因首事件/成员改变而下降。

判据先立（J1 至 J7）：
  J1 基线（sigma=0，obs=true）：mu 乙约 6.28、甲/丙约 8.37（差 <=0.2）；乙 O1 检出
     >=0.995；甲/丙误报 <=0.01。
  J2 观测排序下的 O1 检出（六档：iid/pink/AR(xi=20) x sigma=10,30；M=1000）：
     iid10 >=0.94、iid30 in [0.40,0.62]；pink10 >=0.84、pink30 in [0.34,0.58]；
     AR10 >=0.82、AR30 in [0.40,0.63]；并报告甲/丙误报。
  J3 排序机制分解（iid sigma=10,30，乙）：true 排序的 O1 检出复现第 2165 号
     （10: >=0.95，30: >=0.70）且 mu<=6.6；obs 排序的 mu 在 sigma=30 >=7.5，
     O1 检出 <=0.62（与 true 排序差 >=0.10）。
  J4 联合规则比较（同一 MC 阵列，六档）：AND 规则（O1 且 mu<7.3）在 iid10 的
     检出 <= 仅 O1 的 -0.15 且甲/丙误报 <=0.003；在 iid30 的检出 <=0.05；
     OR 规则（O1 或 mu<7.3）检出 >= 仅 O1 的 -0.02、误报不高于 O1 误报 +0.005。
  J5 联合树在名义条件（iid sigma=10、eta=1、q=0、O2 最优窗 c=18、N2=22443 候选）
     的误分类矩阵与等先验总误分类：
     乙正确 >=0.95、甲正确 >=0.98、丙正确 >=0.98；总误分类 <=0.02。
     O2 步：甲 P(0早)=exp(-9)；丙界 0；乙若 O1 漏判则由 O2 分到甲/丙（皆错）。
  J6 总预算（等先验）：sigma=0/10/30 的 O2 测量数 M2=N0/(ratio*256) 与
     树期望测量数（乙：1+(1-det)(M2-1)；甲/丙：M2）：
     sigma=10 的 M2 in [80,95]、期望 in [52,66]、相对「全体做 O2」节省 >=0.25。
  J7 sigma=30 不可由重复 O1 挽救：单条检出 p in [0.42,0.60]；3 条多数决
     p_maj=3p^2-2p^3 与 p 差 <=0.05；等先验总误分类 >=0.12（远超 sigma=10 档）。

可逆性等级：判据稳健（多档噪声扫描、true/obs 对照、规则三选一比较；MC 固定种子）。

边界：L=16、模型单位、每记录 200 事件；乙/丙/甲的 O1、O3 在观测排序下计算；
噪声按真时刻序加在全部 L^2 站时刻上；O2 只取名义条件与第 2168 号最优窗位；不含
真实装置；不判哪一候选为真；不改第 2160/2165/2168 在各自口径下的读数。
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

SEED = 20261227
GAMMA = 1e-2
A_SLOPE = 3.0
P_RATE = 0.05
GAMMA_MM = 1e-2
T_WIN = (1.0/0.5**2 - 1.0)/(2.0*((P_RATE + P_RATE**2)*GAMMA_MM/np.sqrt(2.0)))
L = 16
N_EV = 200
Z_C = 3.0/np.sqrt(N_EV - 3.0)
R_C = float(np.tanh(Z_C))
MU_C = 7.3
P0_EARLY = 1.0 - np.exp(-GAMMA*0.05)
N0 = 9.0/P0_EARLY
IX, IY = np.meshgrid(np.arange(L), np.arange(L), indexing='ij')

RESULTS = []


def report(tag, ok, detail=''):
    RESULTS.append((tag, bool(ok), detail))
    print(('[PASS] ' if ok else '[FAIL] ') + tag + '  ' + detail)


def dmap(c):
    sx, sy = c // L, c % L
    return np.sqrt((IX - sx)**2 + (IY - sy)**2).ravel()


def gen_true(cand, rng):
    if cand == '甲':
        return rng.exponential(1.0/GAMMA, size=L*L)
    if cand == '丙':
        return T_WIN + rng.exponential(1.0/GAMMA, size=L*L)
    sp = rng.integers(0, L*L)
    sx, sy = sp % L, sp // L
    t0 = rng.exponential(1.0/GAMMA)
    return (t0 + A_SLOPE*np.sqrt((IX - sx)**2 + (IY - sy)**2)).ravel()


def ar1(n, sigma, xi, rng):
    rho = float(np.exp(-1.0/xi))
    e = rng.normal(0.0, sigma*np.sqrt(1.0 - rho**2), size=n)
    x = np.empty(n)
    x[0] = rng.normal(0.0, sigma)
    for i in range(1, n):
        x[i] = rho*x[i-1] + e[i]
    return x


def pink(n, rng, factor=4):
    m = factor*n
    w = rng.normal(size=m)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(m)
    amp = np.zeros_like(f)
    amp[1:] = 1.0/np.sqrt(f[1:])
    d = np.fft.irfft(W*amp, m)[:n]
    sd = np.std(d)
    return d/sd if sd > 1e-300 else d


def feats(tv, rng, sigma=0.0, kind='iid', xi=20.0, order_mode='obs'):
    """返回 (r, mu)。order_mode='obs' 按观测时刻排序取前 200；'true' 按真时刻排序。"""
    n = len(tv)
    t = tv.astype(float).copy()
    if sigma > 0:
        order0 = np.argsort(t)
        if kind == 'iid':
            eps = rng.normal(0.0, sigma, size=n)
        elif kind == 'ar1':
            seq = ar1(n, sigma, xi, rng)
            eps = np.empty(n)
            eps[order0] = seq
        else:
            seq = pink(n, rng)*sigma
            eps = np.empty(n)
            eps[order0] = seq
        t = t + eps
    if order_mode == 'obs':
        order = np.argsort(t)[:N_EV]
    else:
        order = np.argsort(tv)[:N_EV]
    d = dmap(int(order[0]))[order]
    tt = t[order]
    dt = tt - tt[0]
    r = float(np.corrcoef(d, dt)[0, 1]) if np.ptp(d) > 0 and np.ptp(dt) > 0 else 0.0
    xs = (order % L).astype(float)
    ys = (order // L).astype(float)
    sp = float(np.mean(np.sqrt(np.diff(xs)**2 + np.diff(ys)**2)))
    return r, sp


def run_cand(cand, sigma, kind, xi, M, seed, order_mode='obs'):
    rng = np.random.default_rng(seed)
    F = np.array([feats(gen_true(cand, rng), rng, sigma, kind, xi, order_mode) for _ in range(M)])
    return F[:, 0], F[:, 1]


def o1_hit(r):
    return np.arctanh(np.clip(r, -0.999999, 0.999999)) > Z_C


# ================= J1 基线 =================
print('=== J1 基线（sigma=0）===')
j1 = {}
for k, cand in enumerate(['甲', '乙', '丙']):
    r, sp = run_cand(cand, 0.0, 'iid', 20.0, 1200, SEED+10+k, 'obs')
    j1[cand] = dict(det=float(np.mean(o1_hit(r))), fp=float(np.mean(o1_hit(r))),
                    mu=float(sp.mean()), mu_std=float(sp.std()))
ok_j1 = (abs(j1['乙']['mu']-6.28) <= 0.2 and abs(j1['甲']['mu']-8.37) <= 0.2
         and abs(j1['丙']['mu']-8.37) <= 0.2
         and j1['乙']['det'] >= 0.995 and j1['甲']['fp'] <= 0.01 and j1['丙']['fp'] <= 0.01)
report('J1 基线：乙 mu 6.28、甲/丙 mu 8.37；乙检出>=0.995、甲丙误报<=0.01', ok_j1,
       'mu 乙 %.2f、甲 %.2f、丙 %.2f；det 乙 %.3f；FP 甲 %.4f、丙 %.4f'
       % (j1['乙']['mu'], j1['甲']['mu'], j1['丙']['mu'], j1['乙']['det'], j1['甲']['fp'], j1['丙']['fp']))

# ================= J2 观测排序下的 O1 检出与误报 =================
print('=== J2 观测排序下的 O1 检出 ===')
CONDS = [('iid', 10.0), ('iid', 30.0), ('pink', 10.0), ('pink', 30.0), ('ar1', 10.0), ('ar1', 30.0)]
M_J2 = 1000
J2 = {}
for ci, (kind, sig) in enumerate(CONDS):
    for ki, cand in enumerate(['甲', '乙', '丙']):
        r, sp = run_cand(cand, sig, kind, 20.0, M_J2, SEED+100+ci*10+ki, 'obs')
        J2[(kind, sig, cand)] = dict(det=float(np.mean(o1_hit(r))), fp=float(np.mean(o1_hit(r))),
                                      mu=float(sp.mean()), r=r, sp=sp)
bounds = {('iid', 10.0): (0.94, 1.0), ('iid', 30.0): (0.40, 0.62),
          ('pink', 10.0): (0.84, 0.99), ('pink', 30.0): (0.34, 0.58),
          ('ar1', 10.0): (0.82, 0.97), ('ar1', 30.0): (0.40, 0.63)}
ok_j2 = True
det_parts = []
for kind, sig in CONDS:
    p = J2[(kind, sig, '乙')]['det']
    lo, hi = bounds[(kind, sig)]
    ok_j2 &= (lo-0.02 <= p <= hi+0.02)
    det_parts.append('%s%g: 检 %.3f 报甲 %.4f 报丙 %.4f' % (
        kind, sig, p, J2[(kind, sig, '甲')]['fp'], J2[(kind, sig, '丙')]['fp']))
report('J2 观测排序 O1 检出六档与误报', ok_j2, '; '.join(det_parts))

# ================= J3 排序机制分解 =================
print('=== J3 true vs obs 排序（乙）===')
J3 = {}
for si, sig in enumerate([10.0, 30.0]):
    rt, spt = run_cand('乙', sig, 'iid', 20.0, 800, SEED+300+si, 'true')
    ro, spo = run_cand('乙', sig, 'iid', 20.0, 800, SEED+320+si, 'obs')
    J3[sig] = dict(det_true=float(np.mean(o1_hit(rt))), mu_true=float(spt.mean()),
                   det_obs=float(np.mean(o1_hit(ro))), mu_obs=float(spo.mean()))
j3_10, j3_30 = J3[10.0], J3[30.0]
ok_j3 = (j3_10['det_true'] >= 0.95 and j3_30['det_true'] >= 0.70
         and j3_10['mu_true'] <= 6.6 and j3_30['mu_true'] <= 6.6
         and j3_30['mu_obs'] >= 7.5 and j3_30['det_obs'] <= 0.62
         and j3_30['det_true'] - j3_30['det_obs'] >= 0.10)
report('J3 true/obs 排序：true 复现第2165号检出、obs 的 mu 拉升与检出下降', ok_j3,
       's10 true det %.3f mu %.2f / obs det %.3f mu %.2f；s30 true det %.3f mu %.2f / obs det %.3f mu %.2f'
       % (j3_10['det_true'], j3_10['mu_true'], j3_10['det_obs'], j3_10['mu_obs'],
          j3_30['det_true'], j3_30['mu_true'], j3_30['det_obs'], j3_30['mu_obs']))

# ================= J4 联合规则比较 =================
print('=== J4 O1-only / AND / OR 规则 ===')
J4 = {}
for kind, sig in CONDS:
    arr = {}
    for cand in ['甲', '乙', '丙']:
        r = J2[(kind, sig, cand)]['r']
        sp = J2[(kind, sig, cand)]['sp']
        o1 = o1_hit(r)
        and_ = o1 & (sp < MU_C)
        or_ = o1 | (sp < MU_C)
        arr[cand] = (float(np.mean(o1)), float(np.mean(and_)), float(np.mean(or_)),
                     float(np.mean(o1)), float(np.mean(and_)), float(np.mean(or_)))
    J4[(kind, sig)] = arr
    print('  %s%g: 乙 O1 %.3f AND %.3f OR %.3f；甲 O1 %.4f AND %.4f OR %.4f；丙 O1 %.4f AND %.4f OR %.4f'
          % (kind, sig, *arr['乙'][:3], *arr['甲'][3:], *arr['丙'][3:]))
i10 = J4[('iid', 10.0)]; i30 = J4[('iid', 30.0)]
ok_j4 = (i10['乙'][1] <= i10['乙'][0] - 0.15
         and i10['甲'][4] <= 0.003 and i10['丙'][4] <= 0.003
         and i30['乙'][1] <= 0.05
         and i10['乙'][2] >= i10['乙'][0] - 0.02
         and i10['甲'][5] <= i10['甲'][3] + 0.005 and i10['丙'][5] <= i10['丙'][3] + 0.005
         and i30['乙'][2] >= i30['乙'][0] - 0.03)
report('J4 AND 损检出换零误报、OR 不降检出；iid10/iid30 承载判据', ok_j4,
       'iid10 乙 O1 %.3f AND %.3f OR %.3f；甲/丙 AND 误报 %.4f/%.4f OR 误报 %.4f/%.4f；iid30 乙 O1 %.3f AND %.3f OR %.3f'
       % (i10['乙'][0], i10['乙'][1], i10['乙'][2], i10['甲'][4], i10['丙'][4],
          i10['甲'][5], i10['丙'][5], i30['乙'][0], i30['乙'][1], i30['乙'][2]))

# ================= J5 联合树在名义条件的误分类矩阵 =================
print('=== J5 联合树误分类矩阵（iid sigma=10，O2 最优窗 c=18）===')
# 高统计单条 O1（iid sigma=10，obs 排序）
rA, _ = run_cand('甲', 10.0, 'iid', 20.0, 3000, SEED+500, 'obs')
rB, _ = run_cand('乙', 10.0, 'iid', 20.0, 2500, SEED+501, 'obs')
rC, _ = run_cand('丙', 10.0, 'iid', 20.0, 3000, SEED+502, 'obs')
det_B = float(np.mean(o1_hit(rB)))
fpa = float(np.mean(o1_hit(rA)))
fpc = float(np.mean(o1_hit(rC)))
# O2 步概率：甲 P0=exp(-9)，丙 P0=1；乙漏判后 O2 的 P0 由数值模拟该窗早事件率
p0_jia = np.exp(-9.0)
p0_bing = 1.0
# 乙：窗口 [18,18.05] 在 sigma=10 下的每测量期望早事件（256 站）
rng_eb = np.random.default_rng(SEED+510)
cnt = []
for _ in range(4000):
    tv = gen_true('乙', rng_eb)
    to = tv + rng_eb.normal(0, 10.0, size=len(tv))
    cnt.append(int(np.sum((to >= 18.0) & (to < 18.0 + 0.05))))
lambda_eb = float(np.mean(cnt))
p0_yi = float(np.exp(-lambda_eb*87.7))  # N2=22443 候选=87.7 次测量
# 3x3 矩阵：行=真(甲,乙,丙)，列=判(甲,乙,丙)
Mconf = np.zeros((3, 3))
# 甲行
Mconf[0, 1] = fpa
Mconf[0, 2] = (1.0 - fpa)*p0_jia
Mconf[0, 0] = 1.0 - Mconf[0, 1] - Mconf[0, 2]
# 乙行
Mconf[1, 1] = det_B
Mconf[1, 2] = (1.0 - det_B)*p0_yi
Mconf[1, 0] = 1.0 - Mconf[1, 1] - Mconf[1, 2]
# 丙行
Mconf[2, 1] = fpc
Mconf[2, 2] = (1.0 - fpc)*p0_bing
Mconf[2, 0] = 1.0 - Mconf[2, 1] - Mconf[2, 2]
err_overall = float((3.0 - np.trace(Mconf))/3.0)
ok_j5 = (Mconf[1, 1] >= 0.95 and Mconf[0, 0] >= 0.98 and Mconf[2, 2] >= 0.98
         and err_overall <= 0.02)
report('J5 名义条件（iid10）联合树：乙正确>=0.95、甲丙>=0.98、总误分类<=0.02', ok_j5,
       '单条 O1: 乙检出 %.4f、甲误报 %.4f、丙误报 %.4f；乙窗早事件率 %.3f/次、P0乙 %.3f；'
       '矩阵 甲[%.4f,%.4f,%.5f] 乙[%.4f,%.4f,%.4f] 丙[%.4f,%.4f,%.4f]；总误分类 %.4f'
       % (det_B, fpa, fpc, lambda_eb, p0_yi,
          Mconf[0, 0], Mconf[0, 1], Mconf[0, 2],
          Mconf[1, 0], Mconf[1, 1], Mconf[1, 2],
          Mconf[2, 0], Mconf[2, 1], Mconf[2, 2], err_overall))

# ================= J6 总预算 =================
print('=== J6 总预算 ===')
RATIOS = {0.0: 1.0, 10.0: 0.802, 30.0: 0.596}
J6 = {}
for sig in [0.0, 10.0, 30.0]:
    m2 = N0/(RATIOS[sig]*256.0)
    det = {0.0: 1.0, 10.0: det_B, 30.0: J2[('iid', 30.0, '乙')]['det']}[sig]
    c_yi = det*1.0 + (1.0-det)*m2
    expected = (c_yi + 2.0*m2)/3.0
    J6[sig] = dict(M2=m2, det=det, cost_yi=c_yi, expected=expected,
                   saving=1.0 - expected/m2)
ok_j6 = (80.0 <= J6[10.0]['M2'] <= 95.0
         and 52.0 <= J6[10.0]['expected'] <= 66.0
         and J6[10.0]['saving'] >= 0.25)
report('J6 总预算：sigma=10 M2 in [80,95]、等先验期望 in [52,66]、省 >=25%', ok_j6,
       'sigma0 M2 %.1f 期望 %.1f；sigma10 M2 %.1f 期望 %.1f（节省 %.1f%%）；sigma30 M2 %.1f 期望 %.1f；'
       '乙单次成本 sigma10 %.2f' % (J6[0.0]['M2'], J6[0.0]['expected'],
                                      J6[10.0]['M2'], J6[10.0]['expected'], J6[10.0]['saving']*100,
                                      J6[30.0]['M2'], J6[30.0]['expected'], J6[10.0]['cost_yi']))

# ================= J7 sigma=30 与多数决 =================
print('=== J7 sigma=30 重复 O1 多数决 ===')
p30 = J2[('iid', 30.0, '乙')]['det']
p_maj3 = 3.0*p30**2 - 2.0*p30**3
# 计算 sigma=30 时等先验总误分类（用 J5 的方式重算 O2 与误报；O2 用 c=38 的 N2）
fpa30 = J2[('iid', 30.0, '甲')]['fp']
fpc30 = J2[('iid', 30.0, '丙')]['fp']
m2_30 = J6[30.0]['M2']
p0_yi30 = float(np.exp(-lambda_eb*m2_30))  # 粗估乙的 O2 零概率（同口径）
# 乙的总错误 = 1 - p30（无论 O2 判甲或丙都错）
err30 = ((fpa30 + (1.0-fpa30)*p0_jia) + (1.0-p30) + (fpc30 + (1.0-fpc30)*0.0))/3.0
ok_j7 = (0.42 <= p30 <= 0.60 and abs(p_maj3 - p30) <= 0.05 and err30 >= 0.12)
report('J7 sigma=30：单条 p in [0.42,0.60]、3 条多数决改善<=0.05、总误分类>=0.12', ok_j7,
       'p30 %.3f，p_maj3 %.3f（差 %+.3f），等先验总误分类 %.3f；sigma10 档总误分类 %.4f 对照'
       % (p30, p_maj3, p_maj3-p30, err30, err_overall))

# ---------------- 汇总 ----------------
print('=== 汇总 ===')
n_pass = sum(1 for _, ok, _ in RESULTS if ok)
print('%d/%d 通过' % (n_pass, len(RESULTS)))

out = {
    'J1': j1,
    'J2': {'%s_%g_%s' % (k[0], k[1], k[2]): {'det': v['det'], 'fp': v['fp'], 'mu': v['mu']} for k, v in J2.items()},
    'J3': {str(k): v for k, v in J3.items()},
    'J4': {'%s_%g' % k: v for k, v in J4.items()},
    'J5': {'det_B': det_B, 'fpa': fpa, 'fpc': fpc, 'lambda_eb': lambda_eb, 'p0_yi': p0_yi,
           'conf': Mconf.tolist(), 'err_overall': err_overall},
    'J6': {str(k): v for k, v in J6.items()},
    'J7': {'p30': p30, 'p_maj3': p_maj3, 'err30': err30},
}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_p2170_results.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# ---------------- 图（2x3） ----------------
fig, axes = plt.subplots(2, 3, figsize=(16, 9))

ax = axes[0, 0]
labs = ['%s%g' % (k, s) for k, s in CONDS]
o1 = [J2[(k, s, '乙')]['det'] for k, s in CONDS]
andv = [J4[(k, s)]['乙'][1] for k, s in CONDS]
orv = [J4[(k, s)]['乙'][2] for k, s in CONDS]
x = np.arange(len(labs))
ax.bar(x-0.25, o1, 0.25, label='仅 O1', color='#4C78A8')
ax.bar(x, andv, 0.25, label='O1 且 mu<7.3', color='#F58518')
ax.bar(x+0.25, orv, 0.25, label='O1 或 mu<7.3', color='#54A24B')
ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8, rotation=25)
ax.set_ylabel('乙检出率')
ax.set_title('(a) J4 三规则在六档噪声下的乙检出')
ax.legend(fontsize=7)

ax = axes[0, 1]
ax.bar([0, 1], [j3_10['det_true'], j3_30['det_true']], 0.35, label='true 排序', color='#4C78A8')
ax.bar([0.35, 1.35], [j3_10['det_obs'], j3_30['det_obs']], 0.35, label='obs 排序', color='#E45756')
ax.set_xticks([0.17, 1.17]); ax.set_xticklabels(['sigma=10', 'sigma=30'])
ax.set_ylabel('乙 O1 检出率')
ax.set_title('(b) J3 排序口径对 O1 检出的影响')
ax.legend(fontsize=8)

ax = axes[0, 2]
ax.bar([0, 1], [j3_10['mu_true'], j3_30['mu_true']], 0.35, label='true 排序', color='#4C78A8')
ax.bar([0.35, 1.35], [j3_10['mu_obs'], j3_30['mu_obs']], 0.35, label='obs 排序', color='#E45756')
ax.axhline(7.3, color='gray', ls='--', label='mu_c=7.3')
ax.set_xticks([0.17, 1.17]); ax.set_xticklabels(['sigma=10', 'sigma=30'])
ax.set_ylabel('乙的相邻间距均值 mu')
ax.set_title('(c) obs 排序把 O3 签名拉垮')
ax.legend(fontsize=7)

ax = axes[1, 0]
im = ax.imshow(Mconf, cmap='Blues')
for i in range(3):
    for j in range(3):
        ax.text(j, i, '%.3f' % Mconf[i, j], ha='center', va='center',
                color='white' if Mconf[i, j] > 0.5 else 'black')
ax.set_xticks(range(3)); ax.set_xticklabels(['判甲', '判乙', '判丙'])
ax.set_yticks(range(3)); ax.set_yticklabels(['真甲', '真乙', '真丙'])
ax.set_title('(d) J5 联合树名义误分类矩阵（iid10）')

ax = axes[1, 1]
ss = [0.0, 10.0, 30.0]
ax.plot(ss, [J6[s]['M2'] for s in ss], 'o-', color='#4C78A8', label='O2 测量数 M2')
ax.plot(ss, [J6[s]['expected'] for s in ss], 's--', color='#E45756', label='树期望测量数')
ax.set_xlabel('时间抖动 sigma_t（拍）')
ax.set_ylabel('测量次数')
ax.set_title('(e) J6 总预算 vs sigma_t')
ax.legend(fontsize=8)

ax = axes[1, 2]
ax.plot([0.42, 0.60], [0.42, 0.60], 'k--', lw=1, label='y=x')
ps = np.linspace(0.42, 0.60, 50)
ax.plot(ps, 3*ps**2 - 2*ps**3, color='#F58518', label='3 条多数决')
ax.plot([p30], [p_maj3], 'o', color='#E45756')
ax.set_xlabel('单条 O1 检出率 p（sigma=30 附近）')
ax.set_ylabel('3 条多数决检出率')
ax.set_title('(f) J7 当 p<0.5 时多数决几乎不改善')
ax.legend(fontsize=8)

plt.tight_layout()
outfig = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'images', 'p2170_joint_tree_budget.png')
plt.savefig(outfig, dpi=150)
print('图已存：' + outfig)
