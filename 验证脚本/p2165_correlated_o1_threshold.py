# -*- coding: utf-8 -*-
r"""p2165_correlated_o1_threshold.py

判据第 2165 号：P4-6 判决侧 O1 的相关噪声谱——AR(1)/1/f 下的单次检出率、
非单调谷与白噪声闭式失效。

背景：第 2160 号把 O1 门槛改成「一次 200 事件记录、单样本阈值
z_c=3/sqrt(N_ev-3)」的单次检出率表，但噪声模型是独立加性噪声；
第 1839 号 S4 已把「相关噪声须另给噪声谱」登记为 O1 行的明文条件。
本轮把噪声谱模型补齐：噪声加在每个事件的绝对时刻
  t_i^{obs} = t_i + eps_i,
  dt_i = t_i^{obs} - t_0^{obs} = (t_i - t_0) + (eps_i - eps_0),
eps_i 的边际方差 sigma^2。首事件噪声 eps_0 是共模常数，不改变相关系数 r，
故 iid 时刻噪声与第 2160 号「dt 上加 sigma 噪声」在 r 上等价。
三类谱型：
  iid   独立高斯，eps_i ~ N(0, sigma^2)；
  ar1   平稳 AR(1)，边际方差 sigma^2、相关 rho(m)=exp(-m/xi)（第 1630 号结构）；
  pink  1/f 噪声，FFT 幅度 1/sqrt(f)、unit std 后乘 sigma（第 1635 号生成器）。

判据先立（J1 至 J8）：
  J1 冒烟与口径复现：iid 时刻噪声在 sigma=10,30 的检出率与第 2160 号
     dt 噪声读数（1.000、0.784）一致（差 <=0.05），中位 r 与闭式
     （0.661、0.284）差 <=0.04；AR(1) xi=0.1（短关联极限）与 iid 差 <=0.06。
  J2 AR(1) 非单调谷（sigma=30，xi 网格 0.1 至 3000）：
     存在中间谷，min_{xi in [3,100]} 检出 <=0.70 且低于两端 >=0.10；
     xi=3000 检出 >=0.95（长关联共模消去使信号恢复）。
  J3 1/f 比白噪声更伤（sigma=10,30，两独立种子）：
     sigma=30 两 seed 检出均 <=0.70 且两 seed 差 <=0.12，低于 iid 至少 0.10；
     sigma=10 两 seed 均 >=0.90；sigma=30 的 1/f 检出与 iid sigma=40 档
     同量级（差 <=0.12，等效放大 ~1.3 倍）。
  J4 甲误报在五谱型 x 两 sigma 下全面稳健：
     所有档 FP <=0.01，无某谱型系统性抬高（最大 <=0.008）。
  J5 r 分布宽度机制（sigma=30，iid vs AR xi=20 vs pink）：
     std(r) 比值 >=2.5 倍；q10 相关噪声 <=0 而 iid >=0.10；
     但中位 r 不低于 iid 超过 0.03；检出却下降 >=0.10。
  J6 延迟梯度伪影不被噪声保护（甲，sigma=10，三谱型，b=0/0.5/1/2）：
     FP(b=2) >=0.30；FP(b=0.5) <=0.04；FP 随 b 不降；FP(b=0) <=0.01。
  J7 量化与相关噪声联合：AR xi=20 与 pink 在 sigma=10,30 两档，
     叠加 sigma_q=10 的量化（Delta_q=10 sqrt(12)）：
     |det(+quant)-det(alone)| <=0.10 且不出现叠加后变好 >0.02（量化不主导、不救场）。
  J8 白噪声闭式失效判据（sigma=30）：
     |det_white - min_{xi in [3,100]} det_AR| >=0.15 且 |det_white - det_pink| >=0.15
     ——「直接套白噪声检出率表」判否，须报噪声谱。

可逆性等级：判据稳健（既有读数复现、跨两独立种子、五谱型扫描与恒真型
假阳对照；AR 谷与 1/f 下降均有多档承载）。

边界：模型内 L=16、每测量 200 事件、模型单位；噪声加在按真时刻排序的
前 200 个事件上（不按噪声后重排）；相关噪声按事件序号而非绝对时间刻度
（与第 1630/1635 号的离散序号口径一致）；不含真实装置；只评 O1，不涉 O3/O2。
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

SEED = 20261226
GAMMA_NUC = 1e-2
A_SLOPE = 3.0
P_RATE = 0.05
GAMMA_MM = 1e-2
T_WIN = (1.0/0.5**2 - 1.0)/(2.0*((P_RATE + P_RATE**2)*GAMMA_MM/np.sqrt(2.0)))
L = 16
N_EV = 200
Z_C = 3.0/np.sqrt(N_EV - 3.0)
IX, IY = np.meshgrid(np.arange(L), np.arange(L), indexing='ij')

RESULTS = []


def report(tag, ok, detail=''):
    RESULTS.append((tag, bool(ok), detail))
    print(('[PASS] ' if ok else '[FAIL] ') + tag + '  ' + detail)


def dmap(center):
    sx, sy = center // L, center % L
    return np.sqrt((IX - sx)**2 + (IY - sy)**2).ravel()


def gen_one(cand, rng):
    if cand == '甲':
        return rng.exponential(1.0/GAMMA_NUC, size=L*L)
    if cand == '丙':
        return T_WIN + rng.exponential(1.0/GAMMA_NUC, size=L*L)
    sp = rng.integers(0, L*L)
    sx, sy = sp % L, sp // L
    t0 = rng.exponential(1.0/GAMMA_NUC)
    return (t0 + A_SLOPE*np.sqrt((IX - sx)**2 + (IY - sy)**2)).ravel()


def ar1(n, sigma, xi, rng):
    """平稳 AR(1)：边际方差 sigma^2，rho(m)=exp(-m/xi)。"""
    rho = float(np.exp(-1.0/xi))
    e = rng.normal(0.0, sigma*np.sqrt(1.0 - rho**2), size=n)
    x = np.empty(n)
    x[0] = rng.normal(0.0, sigma)
    for i in range(1, n):
        x[i] = rho*x[i-1] + e[i]
    return x


def pink(n, rng, factor=4):
    """FFT 合成 1/f（频域 1/sqrt(f)），unit std；第 1635 号生成器。"""
    m = factor*n
    w = rng.normal(size=m)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(m)
    amp = np.zeros_like(f)
    amp[1:] = 1.0/np.sqrt(f[1:])
    d = np.fft.irfft(W*amp, m)[:n]
    sd = np.std(d)
    return d/sd if sd > 1e-300 else d


def sample_r(cand, rng, sigma=0.0, kind='iid', xi=1.0, quant=0.0, delay_b=0.0):
    """事件绝对时刻加噪（iid/ar1/pink），可选延迟梯度与时间戳量化。"""
    tv = gen_one(cand, rng)
    order = np.argsort(tv)[:N_EV]
    t = tv[order].astype(float).copy()
    d = dmap(int(order[0]))[order]
    if delay_b:
        t = t + delay_b*d
    if sigma > 0:
        if kind == 'iid':
            eps = rng.normal(0.0, sigma, size=N_EV)
        elif kind == 'ar1':
            eps = ar1(N_EV, sigma, xi, rng)
        elif kind == 'pink':
            eps = pink(N_EV, rng)*sigma
        t = t + eps
    if quant > 0:
        t = quant*np.round(t/quant)
    dt = t - t[0]
    if np.ptp(d) == 0 or np.ptp(dt) == 0:
        return 0.0
    return float(np.corrcoef(d, dt)[0, 1])


def measure(cand, sigma, kind, xi=1.0, M=600, seed=0, quant=0.0, delay_b=0.0):
    rng = np.random.default_rng(seed)
    rs = np.array([sample_r(cand, rng, sigma, kind, xi, quant, delay_b) for _ in range(M)])
    z = np.arctanh(np.clip(rs, -0.999999, 0.999999))
    return dict(p=float(np.mean(z > Z_C)), med=float(np.median(rs)),
                std=float(np.std(rs)), q10=float(np.quantile(rs, 0.10)),
                q90=float(np.quantile(rs, 0.90)))


# ================= J1 冒烟与口径复现 =================
print('=== J1 冒烟与口径复现 ===')
j1_iid10 = measure('乙', 10.0, 'iid', M=800, seed=SEED+1)
j1_iid30 = measure('乙', 30.0, 'iid', M=800, seed=SEED+2)
j1_ar01 = measure('乙', 30.0, 'ar1', xi=0.1, M=800, seed=SEED+3)
ok_j1 = (abs(j1_iid10['p'] - 1.000) <= 0.05 and abs(j1_iid30['p'] - 0.784) <= 0.05
         and abs(j1_iid10['med'] - 0.661) <= 0.04 and abs(j1_iid30['med'] - 0.284) <= 0.04
         and abs(j1_ar01['p'] - j1_iid30['p']) <= 0.06)
report('J1 复现第2160号 iid 读数与短关联极限', ok_j1,
       'iid s10 det %.3f med %.3f；s30 det %.3f med %.3f（exp 1.000/0.784、0.661/0.284）；'
       'ar xi=0.1 det %.3f' % (j1_iid10['p'], j1_iid10['med'], j1_iid30['p'], j1_iid30['med'], j1_ar01['p']))

# ================= J2 AR(1) 非单调谷 =================
print('=== J2 AR(1) 非单调谷 ===')
XIS = [0.1, 1.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 300.0, 1000.0, 3000.0]
j2 = {}
for k, xi in enumerate(XIS):
    j2[xi] = measure('乙', 30.0, 'ar1', xi=xi, M=600, seed=SEED+100+k)
mid = [j2[xi]['p'] for xi in XIS if 3.0 <= xi <= 100.0]
p_min = min(mid)
p_long = j2[3000.0]['p']
p_short = j2[0.1]['p']
ok_j2 = (p_min <= 0.70 and p_min <= p_short - 0.10 and p_min <= p_long - 0.15 and p_long >= 0.95)
report('J2 AR(1) 在 sigma=30 的中间谷与长关联恢复', ok_j2,
       'det: ' + ', '.join('%g:%.3f' % (xi, j2[xi]['p']) for xi in XIS)
       + '；min(mid) %.3f，末档 %.3f' % (p_min, p_long))

# ================= J3 1/f 比白噪声更伤 =================
print('=== J3 1/f 比白噪声更伤 ===')
j3 = {}
for s in [10.0, 30.0]:
    for sd in [0, 1]:
        j3[('pink', s, sd)] = measure('乙', s, 'pink', M=800, seed=SEED+200+int(s)*10+sd)
j3['iid40'] = measure('乙', 40.0, 'iid', M=800, seed=SEED+240)
pk30 = [j3[('pink', 30.0, sd)]['p'] for sd in [0, 1]]
pk10 = [j3[('pink', 10.0, sd)]['p'] for sd in [0, 1]]
ok_j3 = (max(pk30) <= 0.70 and abs(pk30[0]-pk30[1]) <= 0.12
         and max(pk30) <= j1_iid30['p'] - 0.10
         and min(pk10) >= 0.90
         and abs(np.mean(pk30) - j3['iid40']['p']) <= 0.12)
report('J3 1/f 在 sigma=30 检出下降、sigma=10 仍高、与 iid sigma=40 同量级', ok_j3,
       'pink s30 两seed %.3f/%.3f（iid s30 %.3f）；pink s10 %.3f/%.3f；iid s40 %.3f'
       % (pk30[0], pk30[1], j1_iid30['p'], pk10[0], pk10[1], j3['iid40']['p']))

# ================= J4 甲误报五谱型 x 两 sigma =================
print('=== J4 甲误报五谱型 x 两 sigma ===')
SPECS = [('iid', 0.0), ('ar1', 5.0), ('ar1', 20.0), ('ar1', 1000.0), ('pink', 0.0)]
j4 = {}
for s in [10.0, 30.0]:
    for k, (kind, xi) in enumerate(SPECS):
        j4[(kind, xi, s)] = measure('甲', s, kind, xi=xi, M=1200, seed=SEED+300+int(s)+10*k)
fps = [v['p'] for v in j4.values()]
ok_j4 = max(fps) <= 0.01 and max(fps) <= 0.008
report('J4 甲误报五谱型两档全部 <=0.8%（判否线稳健）', ok_j4,
       'max FP %.4f；' % max(fps)
       + '；'.join('%s/s%d %.4f' % (lab, s, j4[(SPECS[k][0], SPECS[k][1], s)]['p'])
                   for s in [10.0, 30.0] for k, lab in enumerate(['iid', 'ar5', 'ar20', 'ar1000', 'pink'])))

# ================= J5 r 分布宽度机制 =================
print('=== J5 r 分布宽度机制 ===')
j5_iid = measure('乙', 30.0, 'iid', M=800, seed=SEED+2)
j5_ar = j2[20.0]  # M=600 same config; reuse J2 xi=20
j5_pk = j3[('pink', 30.0, 0)]
ratio_ar = j5_ar['std']/j5_iid['std']
ratio_pk = j5_pk['std']/j5_iid['std']
ok_j5 = (ratio_ar >= 2.5 and ratio_pk >= 2.5
         and j5_ar['q10'] <= 0.0 and j5_pk['q10'] <= 0.0 and j5_iid['q10'] >= 0.10
         and j5_iid['p'] - j5_ar['p'] >= 0.10 and j5_iid['p'] - j5_pk['p'] >= 0.10
         and j5_ar['med'] >= j5_iid['med'] - 0.03 and j5_pk['med'] >= j5_iid['med'] - 0.03)
report('J5 相关噪声拓宽 r 分布（std>=2.5倍、q10<=0、中位不降而检出降）', ok_j5,
       'std: iid %.3f、ar20 %.3f、pink %.3f（比 %.1f/%.1f）；q10: %.3f/%.3f/%.3f；'
       'med: %.3f/%.3f/%.3f；det: %.3f/%.3f/%.3f'
       % (j5_iid['std'], j5_ar['std'], j5_pk['std'], ratio_ar, ratio_pk,
          j5_iid['q10'], j5_ar['q10'], j5_pk['q10'],
          j5_iid['med'], j5_ar['med'], j5_pk['med'],
          j5_iid['p'], j5_ar['p'], j5_pk['p']))

# ================= J6 延迟梯度伪影不被噪声保护 =================
print('=== J6 延迟梯度伪影不被噪声保护 ===')
B_GRID = [0.0, 0.5, 1.0, 2.0]
j6 = {}
for kind, xi in [('iid', 0.0), ('ar1', 20.0), ('pink', 0.0)]:
    for b in B_GRID:
        j6[(kind, xi, b)] = measure('甲', 10.0, kind, xi=xi, M=800, seed=SEED+400+int(b*10),
                                    delay_b=b)['p']
ok_j6 = True
for kind, xi in [('iid', 0.0), ('ar1', 20.0), ('pink', 0.0)]:
    seq = [j6[(kind, xi, b)] for b in B_GRID]
    ok_j6 &= (seq[0] <= 0.01 and seq[1] <= 0.04 and seq[3] >= 0.30
              and all(seq[i] <= seq[i+1] + 0.02 for i in range(len(seq)-1)))
report('J6 噪声不稀释延迟梯度伪影（b=2 FP>=30%、b=0.5<=4%）', ok_j6,
       '; '.join('%s%s: %s' % (kind, ('%.1g' % xi) if kind == 'ar1' else '',
                                 '/'.join('%.3f' % j6[(kind, xi, b)] for b in B_GRID))
                 for kind, xi in [('iid', 0.0), ('ar1', 20.0), ('pink', 0.0)])
       + '（b=0/0.5/1/2）')

# ================= J7 量化与相关噪声联合 =================
print('=== J7 量化与相关噪声联合 ===')
DQ = 10.0*np.sqrt(12.0)
j7 = {}
for s in [10.0, 30.0]:
    j7[('ar1', s, 'alone')] = measure('乙', s, 'ar1', xi=20.0, M=800, seed=SEED+500+int(s))
    j7[('ar1', s, 'quant')] = measure('乙', s, 'ar1', xi=20.0, M=800, seed=SEED+520+int(s), quant=DQ)
    j7[('pink', s, 'alone')] = measure('乙', s, 'pink', M=800, seed=SEED+540+int(s))
    j7[('pink', s, 'quant')] = measure('乙', s, 'pink', M=800, seed=SEED+560+int(s), quant=DQ)
ok_j7 = True
for kind in ['ar1', 'pink']:
    for s in [10.0, 30.0]:
        a = j7[(kind, s, 'alone')]['p']
        q = j7[(kind, s, 'quant')]['p']
        ok_j7 &= (abs(q - a) <= 0.10 and q <= a + 0.02)
report('J7 叠加量化不主导、不救场（|差|<=0.10 且不变好）', ok_j7,
       '; '.join('%s s%d: 单独 %.3f / +量化 %.3f（差 %+.3f）'
                 % (kind, s, j7[(kind, s, 'alone')]['p'], j7[(kind, s, 'quant')]['p'],
                    j7[(kind, s, 'quant')]['p'] - j7[(kind, s, 'alone')]['p'])
                 for kind in ['ar1', 'pink'] for s in [10.0, 30.0]))

# ================= J8 白噪声闭式失效判据 =================
print('=== J8 白噪声闭式失效判据 ===')
d_white = j1_iid30['p']
d_ar_min = min(j2[xi]['p'] for xi in XIS if 3.0 <= xi <= 100.0)
d_pink = np.mean(pk30)
ok_j8 = (abs(d_white - d_ar_min) >= 0.15 and abs(d_white - d_pink) >= 0.15)
report('J8 sigma=30 白噪声表对相关噪声失效（AR 谷底与 1/f 两路差 >=0.15，判否直接套用）', ok_j8,
       'white %.3f vs AR谷底 %.3f（差 %.3f）、pink %.3f（差 %.3f）'
       % (d_white, d_ar_min, d_white - d_ar_min, float(d_pink), d_white - float(d_pink)))

# ---------------- 汇总 ----------------
print('=== 汇总 ===')
n_pass = sum(1 for _, ok, _ in RESULTS if ok)
print('%d/%d 通过' % (n_pass, len(RESULTS)))

out = {
    'J1': {'iid10': j1_iid10, 'iid30': j1_iid30, 'ar01': j1_ar01},
    'J2': {str(x): j2[x] for x in XIS},
    'J3': {str(k): v for k, v in j3.items()},
    'J4': {str(k): v for k, v in j4.items()},
    'J5': {'iid': j5_iid, 'ar20': j5_ar, 'pink': j5_pk},
    'J6': {str(k): v for k, v in j6.items()},
    'J7': {str(k): v for k, v in j7.items()},
    'J8': {'white': d_white, 'ar_min': d_ar_min, 'pink': float(d_pink)},
}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_p2165_results.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# ---------------- 出图（2x3） ----------------
fig, axes = plt.subplots(2, 3, figsize=(16, 9))

ax = axes[0, 0]
ax.semilogx(XIS, [j2[x]['p'] for x in XIS], 'o-', color='#4C78A8', label='AR(1) 检出率')
ax.axhline(d_white, color='#54A24B', ls='--', label='白噪声闭式档 %.3f' % d_white)
ax.axhline(0.95, color='gray', ls=':', lw=1)
ax.set_xlabel('相关长度 xi（事件序号）')
ax.set_ylabel('乙单次检出率（sigma=30）')
ax.set_title('(a) J2 AR(1) 非单调谷与长关联恢复')
ax.legend(fontsize=8)

ax = axes[0, 1]
s_axis = [10.0, 30.0]
ax.plot([1, 2], pk10, 's-', color='#E45756', label='1/f 两 seed')
ax.plot([1, 2], pk30, 's-', color='#E45756')
ax.axhline(j1_iid10['p'], color='#4C78A8', ls='--', label='iid sigma=10')
ax.axhline(j1_iid30['p'], color='#54A24B', ls='--', label='iid sigma=30')
ax.set_xticks([1, 2]); ax.set_xticklabels(['sigma=10', 'sigma=30'])
ax.set_ylabel('乙单次检出率')
ax.set_title('(b) J3 1/f 检出率（sigma=30 明显下移）')
ax.legend(fontsize=8)

ax = axes[0, 2]
labels4 = ['iid', 'ar5', 'ar20', 'ar1000', 'pink']
vals4 = [j4[(SPECS[k][0], SPECS[k][1], 30.0)]['p']*100 for k in range(5)]
ax.bar(range(5), vals4, color='#4C78A8')
ax.axhline(0.8, color='#E45756', ls='--', label='0.8% 线')
ax.set_xticks(range(5)); ax.set_xticklabels(labels4)
ax.set_ylabel('甲误报率（%）')
ax.set_title('(c) J4 甲误报（sigma=30，五谱型）')
ax.legend(fontsize=8)

ax = axes[1, 0]
# 用 q10/中位/q90 画区间条呈现分布宽度
data = [j5_iid, j5_ar, j5_pk]
pos = [0, 1, 2]
for p, d in zip(pos, data):
    ax.plot([d['q10'], d['q90']], [p, p], '-', color='#4C78A8' if p == 0 else ('#F58518' if p == 1 else '#E45756'), lw=3)
    ax.plot([d['med']], [p], 'o', color='black')
ax.set_yticks(pos); ax.set_yticklabels(['iid', 'AR xi=20', '1/f'])
ax.set_xlabel('相关系数 r 的 10%–90% 区间与中位（sigma=30）')
ax.set_title('(d) J5 r 分布宽度（std: %.2f / %.2f / %.2f）' % (j5_iid['std'], j5_ar['std'], j5_pk['std']))

ax = axes[1, 1]
for kind, xi, col, lab in [('iid', 0.0, '#4C78A8', 'iid'), ('ar1', 20.0, '#F58518', 'AR xi=20'), ('pink', 0.0, '#E45756', '1/f')]:
    ax.plot(B_GRID, [j6[(kind, xi, b)] for b in B_GRID], 'o-', color=col, label=lab)
ax.axhline(0.05, color='gray', ls=':', lw=1)
ax.set_xlabel('读出延迟梯度 b（拍/格）')
ax.set_ylabel('甲误报率（sigma=10）')
ax.set_title('(e) J6 噪声不稀释延迟伪影')
ax.legend(fontsize=8)

ax = axes[1, 2]
xs = []
for kind in ['ar1', 'pink']:
    for s in [10.0, 30.0]:
        xs.append((kind + '/s%d' % s, j7[(kind, s, 'alone')]['p'], j7[(kind, s, 'quant')]['p']))
w = 0.35
ax.bar(np.arange(4)-w/2, [x[1] for x in xs], w, label='单独相关噪声', color='#4C78A8')
ax.bar(np.arange(4)+w/2, [x[2] for x in xs], w, label='+量化', color='#F58518')
ax.set_xticks(range(4)); ax.set_xticklabels([x[0] for x in xs], fontsize=8)
ax.set_ylabel('乙单次检出率')
ax.set_title('(f) J7 量化叠加')
ax.legend(fontsize=8)

plt.tight_layout()
outfig = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'images', 'p2165_correlated_o1_threshold.png')
plt.savefig(outfig, dpi=150)
print('图已存：' + outfig)
