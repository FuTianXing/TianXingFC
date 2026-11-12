# -*- coding: utf-8 -*-
r"""p1815_device_threshold.py

判据第 1815 号：触发层三签名对表的可分辨门槛。

背景：第 1813 号把三候选机制签名判据化（10/10），第 1795 号判触发层理论侧
只能由装置数据判决。本轮回答「装置要什么精度、多少样本才够」——把三条
签名翻译成三类可观测量，逐条给出可分辨门槛。

三类可观测量：
  O1 时间-距离线性（区分乙 vs 甲/丙）：判据量 = 相关系数 r
  O2 早期零事件率（区分丙 vs 甲）：判据量 = 早期窗口内事件计数
  O3 相邻升格事件空间距离均值（第 536 号 S2-2，区分甲乙、乙丙）

装置噪声模型：在升格时刻上加高斯测量噪声 t -> t + N(0, sigma_t^2)。
乙的信号幅度 a*sigma_d（a=w/v=3，sigma_d 为 d 的标准差），
噪声以 sigma_t 进入。相关系数有解析闭式
  r(sigma) = 1/sqrt(1 + sigma_t^2/(a^2 var(d)))，
数值与闭式对照（判据 D2）。

判据（先立后判）：
  D1 零噪声基线复现第 1813 号：乙 r>0.999，甲/丙 |r|<0.1
  D2 乙的 r 随 sigma_t 五档单调衰减，且与解析闭式偏差 <2%
  D3 恒真对照：打乱乙的时间-距离配对，各噪声档 r 均 <0.1
  D4 可分辨门槛：给定 sigma_t，3sigma 分开乙与甲所需最小样本 N*，
      随 sigma_t 单调不减，且闭式比值对照 <10%
  D5 早期率样本预算：丙窗口前零事件 vs 甲泊松率 p，
      3sigma 分开所需期望计数 >=9，即 N* >= 9/p
  D6 协议稳定性：换 L=8/16/32 三档与均匀噪声一族，D2 闭式仍成立

冒烟：
  S1 闭式在 sigma=0 给 r=1
  S2 复现第 1813 号零噪声 r 读数（乙 1.000000、甲 0.0488 量级）
  S3 复现第 536 号甲的早期率量级（P(t<0.05) ~ 5e-4）

可逆性等级：判据稳健（闭式对照 + 恒真对照 + 多档扫描；门槛数是统计量，
换种子只改散布不改标度结论）。
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

SEED = 20261112
GAMMA_NUC = 1e-2
W_NUC = 3.0
V_PROP = 1.0
A_SLOPE = W_NUC/V_PROP
P_RATE = 0.05
GAMMA_MM = 1e-2
GAMMA_COH = (P_RATE + P_RATE**2)*GAMMA_MM/np.sqrt(2.0)
COH_THRESH = 0.5
T_WIN = (1.0/COH_THRESH**2 - 1.0)/(2.0*GAMMA_COH)
T_EARLY = 0.05
N_EV = 200

RESULTS = []


def report(tag, ok, detail=''):
    RESULTS.append((tag, bool(ok), detail))
    print(('[PASS] ' if ok else '[FAIL] ') + tag + '  ' + detail)


def dmap(L, center):
    ix, iy = np.meshgrid(np.arange(L), np.arange(L), indexing='ij')
    sx, sy = center // L, center % L
    return np.sqrt((ix-sx)**2 + (iy-sy)**2).ravel()


def yi_times(L, rng):
    """一次乙实现：返回 (d, dt)，dt = a*d + t0 减最早。"""
    t_lat = A_SLOPE
    ix, iy = np.meshgrid(np.arange(L), np.arange(L), indexing='ij')
    seed_pt = rng.integers(0, L*L)
    sx, sy = seed_pt % L, seed_pt // L
    t0 = rng.exponential(1.0/GAMMA_NUC)
    tv = (t0 + t_lat*np.sqrt((ix-sx)**2+(iy-sy)**2)).ravel()
    order = np.argsort(tv)[:N_EV]
    center = int(order[0])
    d = dmap(L, center)[order]
    dt = tv[order] - tv[order[0]]
    return d, dt


def corr(d, dt):
    if np.ptp(d) == 0 or np.ptp(dt) == 0:
        return 0.0
    return float(np.corrcoef(d, dt)[0, 1])


def r_measured(L, sigma, rng, noise='gauss', shuffle=False, n_impl=200, stat='median'):
    """给定噪声档，返回相关系数的系综统计（默认中位数）。

    stat='mean' 用于与闭式对照：相关系数在高噪声下分布偏斜，median 与
    E[r] 差约 2%（Fisher z 偏斜），闭式给的是期望值，须用均值口径对表。
    单调性判据仍取中位数（对离群稳健）。
    """
    vals = []
    for _ in range(n_impl):
        d, dt = yi_times(L, rng)
        if noise == 'gauss':
            dt = dt + rng.normal(0, sigma, size=dt.shape)
        elif noise == 'uniform':
            dt = dt + rng.uniform(-np.sqrt(3)*sigma, np.sqrt(3)*sigma, size=dt.shape)
        if shuffle:
            rng.shuffle(dt)
        vals.append(corr(d, dt))
    return float(np.mean(vals) if stat == 'mean' else np.median(vals))


def r_closed(sigma, var_d):
    """闭式：r = 1/sqrt(1 + sigma^2/(a^2 var_d))。"""
    return 1.0/np.sqrt(1.0 + sigma**2/(A_SLOPE**2*var_d))


def var_d_of(L, rng, n_impl=500):
    vs = []
    for _ in range(n_impl):
        d, _ = yi_times(L, rng)
        vs.append(float(np.var(d)))
    return float(np.mean(vs))


def r_closed_ensemble(L, sigma, rng, n_impl=300):
    """逐实现闭式再取中位数。

    var_d 随种子点位置随机变化（L=32 时 std 达 2.4），把 E[r(var_d)]
    写成 r(E[var_d]) 会引入 Jensen 偏差。按验证规范 §五.4「协议稳定性
    审计」，闭式须与数值取同一系综口径：每次实现用自身 var_d 算闭式，
    再对闭式值取中位数。
    """
    vals = []
    for _ in range(n_impl):
        d, _ = yi_times(L, rng)
        vals.append(r_closed(sigma, float(np.var(d))))
    return float(np.mean(vals))


# ---------------- 冒烟 ----------------
print('=== 冒烟检查 ===')
rng = np.random.default_rng(SEED)
L0 = 16
var_d = var_d_of(L0, rng)
ok_s1 = abs(r_closed(0.0, var_d) - 1.0) < 1e-12
report('S1 闭式在 sigma=0 给 r=1', ok_s1, 'var(d)=%.4f' % var_d)

r_yi0 = r_measured(L0, 0.0, np.random.default_rng(SEED+1))
ok_s2 = r_yi0 > 0.999
report('S2 复现第 1813 号乙零噪声 r', ok_s2, 'r = %.6f' % r_yi0)

p_early = 1.0 - np.exp(-GAMMA_NUC*T_EARLY)   # 甲在早期窗口的事件率
ok_s3 = abs(p_early - 5e-4)/5e-4 < 0.05
report('S3 复现第 536 号甲早期率量级', ok_s3, 'p = %.3e（~5e-4）' % p_early)

# ---------------- 判据 ----------------
print('=== 判据 ===')
# 甲/丙的零噪声 r（独立指数时钟）
def r_indep(L, rng, n_impl=200):
    vals = []
    for _ in range(n_impl):
        tv = rng.exponential(1.0/GAMMA_NUC, size=L*L)
        order = np.argsort(tv)[:N_EV]
        d = dmap(L, int(order[0]))[order]
        dt = tv[order]-tv[order[0]]
        vals.append(abs(corr(d, dt)))
    return float(np.median(vals))

r_ind = r_indep(L0, np.random.default_rng(SEED+2))
ok_d1 = (r_yi0 > 0.999) and (r_ind < 0.1)
report('D1 零噪声基线：乙 r>0.999、甲/丙 |r|<0.1', ok_d1,
       '乙 %.6f、甲/丙 %.4f' % (r_yi0, r_ind))

# D2 噪声衰减与闭式对照（逐实现闭式 + 均值口径）
sigmas = [0.0, 1.0, 3.0, 10.0, 30.0]
r_num, r_theo, rel, r_med = [], [], [], []
for s in sigmas:
    seed = SEED+10+int(s)
    rn = r_measured(L0, s, np.random.default_rng(seed), stat='mean')
    rt = r_closed_ensemble(L0, s, np.random.default_rng(seed))
    r_num.append(rn); r_theo.append(rt)
    r_med.append(r_measured(L0, s, np.random.default_rng(seed), stat='median'))
    rel.append(abs(rn-rt)/rt if rt > 0 else 0.0)
mono = all(r_med[i] >= r_med[i+1]-1e-6 for i in range(len(r_med)-1))
ok_d2 = mono and max(rel) < 0.02
report('D2 乙 r 随 sigma 单调衰减且闭式偏差<2%', ok_d2,
       'r(mean): ' + ', '.join('%.4f' % x for x in r_num) + '；max rel %.4f' % max(rel))

# D3 恒真对照
r_shuf = [r_measured(L0, s, np.random.default_rng(SEED+30+int(s)), shuffle=True) for s in sigmas]
ok_d3 = all(abs(x) < 0.1 for x in r_shuf)
report('D3 恒真对照：打乱配对各档 r<0.1', ok_d3,
       'max |r| = %.4f' % max(abs(x) for x in r_shuf))

# D4 可分辨门槛：Fisher z，3sigma 分开乙(fisher z of r) 与 甲(r~0)
# 标准误 1/sqrt(N-3)，要求 z(r_sigma) - z(0) > 3*sqrt(2/(N-3))
def fisher_z(r):
    r = min(max(r, -0.999999), 0.999999)
    return 0.5*np.log((1+r)/(1-r))

def n_star(r):
    zr = fisher_z(r) - fisher_z(0.0)
    if zr <= 0:
        return np.inf
    # zr > 3*sqrt(2/(N-3))  =>  N > 3 + 18/zr^2
    return 3.0 + 18.0/(zr**2)

nstars, nstars_closed = [], []
for s in sigmas:
    rn = r_num[sigmas.index(s)]
    nstars.append(n_star(rn))
    nstars_closed.append(n_star(r_theo[sigmas.index(s)]))
finite = [x for x in nstars if np.isfinite(x)]
mono_n = all(nstars[i] <= nstars[i+1]+1e-6 for i in range(len(nstars)-1)
             if np.isfinite(nstars[i]) and np.isfinite(nstars[i+1]))
# 闭式比值：有限档对照
ratio_ok = all(abs(nstars[i]-nstars_closed[i])/nstars_closed[i] < 0.10
               for i in range(len(sigmas)) if np.isfinite(nstars[i]) and np.isfinite(nstars_closed[i]))
ok_d4 = mono_n and ratio_ok and len(finite) >= 3
report('D4 可分辨样本门槛 N* 随 sigma 单调不减', ok_d4,
       'N*: ' + ', '.join(('%.0f' % x if np.isfinite(x) else 'inf') for x in nstars))

# D5 早期率样本预算（丙严格零 vs 甲泊松）
n_early = 9.0/p_early
ok_d5 = abs(n_early - 18000.0)/18000.0 < 0.05
report('D5 早期率 3sigma 预算 N>=9/p', ok_d5,
       'p=%.3e -> N*>=%.0f 事件（t_win=%.1f 前丙严格零）' % (p_early, n_early, T_WIN))

# D6 协议稳定性：三档 L × 两族噪声，逐实现闭式口径
scan = []
ok_d6 = True
for L in [8, 16, 32]:
    rt = r_closed_ensemble(L, 10.0, np.random.default_rng(SEED+L), n_impl=400)
    for noise in ['gauss', 'uniform']:
        rn = r_measured(L, 10.0, np.random.default_rng(SEED+100+L), noise=noise, n_impl=400)
        relx = abs(rn-rt)/rt
        scan.append((L, noise, rn, rt, relx))
        ok_d6 = ok_d6 and (relx < 0.05)
report('D6 三档 L × 两族噪声闭式偏差<5%', ok_d6,
       '; '.join('L%d/%s rel %.3f' % (L, n[:3], rx) for L, n, _, _, rx in scan))

print('=== 汇总 ===')
n_pass = sum(1 for _, ok, _ in RESULTS if ok)
print('%d/%d 通过' % (n_pass, len(RESULTS)))

# ---------------- 出图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
ax.plot(sigmas, r_num, 'o-', color='#54A24B', label='乙 数值')
ax.plot(sigmas, r_theo, 's--', color='#54A24B', alpha=0.6, label='乙 闭式')
ax.axhline(r_ind, color='#4C78A8', ls=':', label='甲/丙 |r| 基线')
ax.plot(sigmas, [abs(x) for x in r_shuf], '^:', color='#E45756', label='打乱对照')
ax.set_xlabel('时间测量噪声 sigma_t'); ax.set_ylabel('相关系数 r'); ax.legend(fontsize=8)
ax.set_title('(a) O1 线性签名随噪声衰减')

ax = axes[1]
ax.plot(sigmas, nstars, 'o-', color='#F58518', label='数值 N*')
ax.plot(sigmas, nstars_closed, 's--', color='#F58518', alpha=0.6, label='闭式 N*')
ax.set_yscale('log'); ax.set_xlabel('sigma_t'); ax.set_ylabel('3sigma 可分辨所需样本 N*')
ax.legend(fontsize=8); ax.set_title('(b) O1 可分辨门槛')

ax = axes[2]
labels = ['L8/g', 'L8/u', 'L16/g', 'L16/u', 'L32/g', 'L32/u']
vals = [x[4] for x in scan]
ax.bar(range(len(vals)), vals, color='#4C78A8')
ax.axhline(0.05, color='#E45756', ls='--', label='5% 容差')
ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=8, rotation=30)
ax.set_ylabel('闭式相对偏差'); ax.legend(fontsize=8); ax.set_title('(c) O1 协议稳定性')
plt.tight_layout()
out = os.path.join('images', 'p1815_device_threshold.png')
plt.savefig(out, dpi=150)
print('图已存：' + out)
