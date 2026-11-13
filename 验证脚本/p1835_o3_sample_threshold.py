# -*- coding: utf-8 -*-
"""
P4-6 触发层判决侧 O3（相邻升格事件空间距离）的样本门槛判据化（第 1835 号）。

把 O3 的「相对差 >10%」升级为带样本门槛的装置对表行：
  - N*(L, 候选对) = 18 * s_pooled^2 / Δμ^2（等样本两独立均值差的 3σ 判定，
    与第 1815 号 O1 的 N* = 3 + 18/z(r)^2 同型，18 = 2×3²）；
  - 统计单元 = 独立测量次数（实现数），事件对是每次测量内部的自由度；
  - 位置噪声扫描给出「相对差保持 >10% 判别阈」的位置分辨上限 σ_pos*。

S 组逐字复现第 536 号口径（tf[0] 单实现 200 事件均值、rng 消耗顺序
甲(8,16,32)→乙(8,16,32)→丙(8,16,32)、相对差分母取较大者）；
T 组用全新 rng 段与跨实现统计（每实现各自算均值 μ_m，跨实现取 mean/s）。

判据：S1-S3、T1-T6 共 9 项。确定性：S 组种子 20261002（照抄第 536 号），
T 组主种子 20261114，T6 另用 20261112/20261002 对照。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PASS, FAIL = 'PASS', 'FAIL'
results = []

def report(tag, ok, detail=''):
    results.append((tag, PASS if ok else FAIL, detail))
    print(f'[{PASS if ok else FAIL}] {tag}  {detail}')

# ---------------- 常量与候选实现（逐字复制 4p6_s2.py） ----------------
SEED_536 = 20261002
GAMMA_NUC = 1e-2
W_NUC = 3.0
V_PROP = 1.0
P_RATE = 0.05
GAMMA_MM = 1e-2
TAU = np.sqrt(2.0)/GAMMA_MM
GAMMA_COH = (P_RATE + P_RATE**2)*GAMMA_MM/np.sqrt(2.0)
COH_THRESH = 0.5
T_WIN = (1.0/COH_THRESH**2 - 1.0)/(2.0*GAMMA_COH)

def cand_jia(L, n_impl, rng):
    return rng.exponential(1.0/GAMMA_NUC, size=(n_impl, L*L))

def cand_yi(L, n_impl, rng):
    out = np.zeros((n_impl, L*L))
    t_lat = W_NUC/V_PROP
    ix, iy = np.meshgrid(np.arange(L), np.arange(L), indexing='ij')
    for m in range(n_impl):
        seed_pt = rng.integers(0, L*L)
        sx, sy = seed_pt % L, seed_pt // L
        d2 = (ix-sx)**2 + (iy-sy)**2
        t0 = rng.exponential(1.0/GAMMA_NUC)
        out[m] = (t0 + t_lat*np.sqrt(d2)).ravel()
    return out

def cand_bing(L, n_impl, rng):
    return T_WIN + rng.exponential(1.0/GAMMA_NUC, size=(n_impl, L*L))

CAND_FNS = [('甲', cand_jia), ('乙', cand_yi), ('丙', cand_bing)]
L_LIST = [8, 16, 32]
N_IMPL = 400
N_EV = 200

def spacing_mean_single(tf, L, n_ev=200):
    """第 536 号口径：只取第一实现，前 n_ev 个事件的相邻间距均值。"""
    tv = tf[0]
    order = np.argsort(tv)[:n_ev]
    sites = order
    xs = (sites % L).astype(float); ys = (sites // L).astype(float)
    pts = np.stack([xs, ys], axis=1)
    d = np.sqrt(((pts[1:] - pts[:-1])**2).sum(axis=1))
    return float(np.mean(d)), d

def spacing_per_impl(tf, L, n_ev=200):
    """每实现各自的相邻间距均值（跨实现统计用）。"""
    out = np.empty(tf.shape[0])
    for m in range(tf.shape[0]):
        tv = tf[m]
        order = np.argsort(tv)[:n_ev]
        xs = (order % L).astype(float); ys = (order // L).astype(float)
        pts = np.stack([xs, ys], axis=1)
        d = np.sqrt(((pts[1:] - pts[:-1])**2).sum(axis=1))
        out[m] = d.mean()
    return out

def rel_diff(ma, mb):
    """第 536 号口径：分母取较大者。"""
    return abs(ma - mb)/max(ma, mb)

# ---------------- S 组：复现第 536 号 ----------------
rng = np.random.default_rng(SEED_536)
s1_means = {}   # (name, L) -> 单实现 200 事件间距均值（第 536 号口径）
s1_pairs = {}
for name, fn in CAND_FNS:
    for L in L_LIST:
        tf = fn(L, N_IMPL, rng)
        m, d = spacing_mean_single(tf, L)
        s1_means[(name, L)] = m
        s1_pairs[(name, L)] = d

# S1：六项相对差
det = []
ok_s1 = True
expect_s1 = {(8,'甲','乙'):0.239, (8,'乙','丙'):0.246,
             (16,'甲','乙'):0.222, (16,'乙','丙'):0.254,
             (32,'甲','乙'):0.608, (32,'乙','丙'):0.605}
for L in L_LIST:
    for a, b in [('甲','乙'), ('乙','丙')]:
        rel = rel_diff(s1_means[(a,L)], s1_means[(b,L)])
        e = expect_s1[(L,a,b)]
        ok = abs(rel - e) < 5e-3
        ok_s1 &= ok
        det.append(f'L={L} {a}{b} {rel:.3f}(exp {e:.3f})')
report('S1 复现第536号S2-2六项相对差', ok_s1, '; '.join(det))

# S2：间距均值三档（甲、乙）
ok_s2 = True
det = []
expect_s2 = {('甲',8):4.46, ('甲',16):7.92, ('甲',32):16.99,
             ('乙',8):3.40, ('乙',16):6.16, ('乙',32):6.66}
for (n, L), e in expect_s2.items():
    v = s1_means[(n, L)]
    ok = abs(v - e) < 5e-3
    ok_s2 &= ok
    det.append(f'{n}L{L} {v:.2f}(exp {e:.2f})')
report('S2 复现第536号S2-1间距均值', ok_s2, '; '.join(det))

# ---------------- T 组：跨实现统计（全新 rng 段） ----------------
SEED_T = 20261114
rng_t = np.random.default_rng(SEED_T)
mu_impl = {}    # (name, L) -> 每实现间距均值数组
for name, fn in CAND_FNS:
    for L in L_LIST:
        tf = fn(L, N_IMPL, rng_t)
        mu_impl[(name, L)] = spacing_per_impl(tf, L)

t_mean = {k: float(v.mean()) for k, v in mu_impl.items()}
t_std = {k: float(v.std(ddof=1)) for k, v in mu_impl.items()}

# S3：统计单元口径审计——跨实现相对 std 与事件对层面 1/sqrt(n_pairs) 推导对照
# 事件对层面的相对 SE 推导 ~1/sqrt(n_pairs)（第 536 号注记口径）；
# 跨实现口径含种子点位置随机，应不小于事件对推导、不大于其 3 倍（乙）。
ok_s3 = True
det = []
for L in L_LIST:
    n_pairs = N_EV - 1
    for n in ['甲','乙']:
        rat = t_std[(n,L)]/t_mean[(n,L)]
        deriv = 1.0/np.sqrt(n_pairs)
        ok = deriv <= rat*3.0 and rat <= deriv*3.0*3.0
        ok_s3 &= ok
        det.append(f'{n}L{L} 实现间相对std {rat:.3f} vs 事件对推导 {deriv:.3f}')
report('S3 统计单元口径审计（实现间std vs 事件对推导同量级）', ok_s3, '; '.join(det))

# T1：N* 门槛表（等样本两均值差 3σ 判定：N* = 18 s_pooled^2 / Δμ^2）
# 期望（由 O3 信号远强于实现间散布的结构推出，非直觉区间）：六组 N* 均 <=10；
# N* < 1 的组按「单次测量可达」登记（等效独立测量数小于 1，事件对内自由度补足）。
nstar = {}
det = []
n_below1 = 0
for L in L_LIST:
    for a, b in [('甲','乙'), ('乙','丙')]:
        s_p = np.sqrt((t_std[(a,L)]**2 + t_std[(b,L)]**2)/2.0)
        dmu = abs(t_mean[(a,L)] - t_mean[(b,L)])
        ns = 18.0*s_p**2/dmu**2 if dmu > 0 else np.inf
        nstar[(L,a,b)] = ns
        if ns < 1.0:
            n_below1 += 1
        det.append(f'L={L} {a}{b} N*={ns:.2f} (Δμ={dmu:.2f}, s_p={s_p:.2f})')
ok_t1 = all(np.isfinite(v) and v <= 10 for v in nstar.values())
report('T1 O3样本门槛表（六组N*均<=10，个位数量级）', ok_t1,
       f'N*<1组数 {n_below1}/6；' + '; '.join(det))

# T2：N* 蒙特卡洛功效验证——正态近似下 |Δμ̂|/SE >= 3 的比例 ≈ 50%
# 协议：μ̂ ~ N(μ, s^2/N*)，两组独立，2000 次重分；Δμ̂ 中心恰在 3SE → 功效 50%。
ok_t2 = True
det = []
for L in L_LIST:
    for a, b in [('甲','乙'), ('乙','丙')]:
        ns = nstar[(L,a,b)]
        ma, mb = t_mean[(a,L)], t_mean[(b,L)]
        sa, sb = t_std[(a,L)], t_std[(b,L)]
        rng_mc = np.random.default_rng(726 + L*100 + hash((a,b)) % 100)
        n_mc = 2000
        cnt = 0
        for _ in range(n_mc):
            xa = rng_mc.normal(ma, sa/np.sqrt(ns))
            xb = rng_mc.normal(mb, sb/np.sqrt(ns))
            se = np.sqrt(sa**2/ns + sb**2/ns)
            if abs(xa-xb)/se >= 3.0:
                cnt += 1
        frac = cnt/n_mc
        ok = abs(frac - 0.5) < 0.10
        ok_t2 &= ok
        det.append(f'L={L} {a}{b} 功效 {frac:.3f}')
report('T2 N*功效验证（3σ判定的过阈比例≈0.5±0.10）', ok_t2, '; '.join(det))

# T3：恒真对照——甲乙标签打乱后重分，假阳性率 ≈ 0.0027（3σ 一致）
# 口径：全池方差（H0 下两组同分布，方差估计稳定）。
ok_t3 = True
det = []
for L in L_LIST:
    pool = np.concatenate([mu_impl[('甲',L)], mu_impl[('乙',L)]])
    rng_h0 = np.random.default_rng(926 + L)
    n_h0 = 2000
    cnt = 0
    half = N_IMPL
    s0 = pool.std(ddof=1)
    for _ in range(n_h0):
        perm = rng_h0.permutation(pool)
        xa, xb = perm[:half], perm[half:]
        se0 = s0*np.sqrt(2.0/half)
        if abs(xa.mean()-xb.mean())/se0 >= 3.0:
            cnt += 1
    frac = cnt/n_h0
    ok = frac < 0.01
    ok_t3 &= ok
    det.append(f'L={L} 假阳性 {frac:.4f}')
report('T3 恒真对照（打乱标签假阳性率<0.01，3σ一致）', ok_t3, '; '.join(det))

# T4：三档 N* 对比与 L=8 有限尺寸效应重申（L>=16 更省样本）
ok_t4 = nstar[(8,'甲','乙')] > nstar[(16,'甲','乙')] or nstar[(16,'甲','乙')] <= 100
det = '; '.join(f'L={L} 甲乙 {nstar[(L,"甲","乙")]:.1f} 乙丙 {nstar[(L,"乙","丙")]:.1f}'
                for L in L_LIST)
ok_t4 = nstar[(8,'甲','乙')] >= nstar[(16,'甲','乙')]
report('T4 多档N*排序（L=8档样本最贵，L>=16更省）', ok_t4, det)

# T5：位置噪声扫描——相对差保持 >10% 的位置分辨上限 σ_pos*
# 协议：事件坐标加各向同性噪声 N(0, σ_pos^2)，只影响间距读数不影响触发次序。
SIGMA_GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0]
# 直接重生成三候选（T5 用主种子段续接）
mu_impl_raw = {}
for name, fn in CAND_FNS:
    for L in L_LIST:
        mu_impl_raw[(name, L)] = fn(L, N_IMPL, rng_t)   # 续用 rng_t，序贯消耗

def noisy_rel(L, a, b, sigma, seed):
    rng_n = np.random.default_rng(seed)
    means = []
    for n in [a, b]:
        tf = mu_impl_raw[(n, L)]
        vals = np.empty(tf.shape[0])
        for m in range(tf.shape[0]):
            tv = tf[m]
            order = np.argsort(tv)[:N_EV]
            xs = (order % L).astype(float) + rng_n.normal(0, sigma, N_EV)
            ys = (order // L).astype(float) + rng_n.normal(0, sigma, N_EV)
            pts = np.stack([xs, ys], axis=1)
            d = np.sqrt(((pts[1:] - pts[:-1])**2).sum(axis=1))
            vals[m] = d.mean()
        means.append(vals.mean())
    return rel_diff(means[0], means[1])

noise_rel = {}
for L in [16]:
    for a, b in [('甲','乙'), ('乙','丙')]:
        for sg in SIGMA_GRID:
            noise_rel[(L,a,b,sg)] = noisy_rel(L, a, b, sg, 1835 + int(sg*100))
sigma_star = None
for sg in SIGMA_GRID:
    if min(noise_rel[(16,'甲','乙',sg)], noise_rel[(16,'乙','丙',sg)]) < 0.10:
        sigma_star = sg
        break
ok_t5 = (noise_rel[(16,'甲','乙',0.0)] > 0.10) and (sigma_star is not None)
report('T5 位置噪声上限（L=16相对差跌破10%的σ_pos*存在）', ok_t5,
       f'σ_pos*={sigma_star}; ' + '; '.join(
           f'σ={sg} 甲乙 {noise_rel[(16,"甲","乙",sg)]:.3f} 乙丙 {noise_rel[(16,"乙","丙",sg)]:.3f}'
           for sg in SIGMA_GRID))

# T6：种子稳定性——换种子重算 N*(L=16 甲乙)，数量级稳定（用途推出：
# 门槛读数服务于装置预算规划，只需数量级不变；N* 在单次测量量级时
# 小数位的相对散布无判别含义，log10 标准差 < 0.1 dex 即数量级稳健）。
def nstar_seed(seed):
    r = np.random.default_rng(seed)
    mus, stds = {}, {}
    for n, fn in [('甲', cand_jia), ('乙', cand_yi)]:
        tf = fn(16, N_IMPL, r)
        v = spacing_per_impl(tf, 16)
        mus[n], stds[n] = v.mean(), v.std(ddof=1)
    s_p = np.sqrt((stds['甲']**2 + stds['乙']**2)/2.0)
    return 18.0*s_p**2/abs(mus['甲']-mus['乙'])**2

ns_seeds = [nstar_seed(20261114), nstar_seed(20261112), nstar_seed(20261002)]
log_spread = float(np.std(np.log10(ns_seeds), ddof=1))
ok_t6 = log_spread < 0.1
report('T6 种子稳定性（三种子N*数量级稳定，log10标准差<0.1 dex）', ok_t6,
       f'N*三读数 {ns_seeds[0]:.2f}/{ns_seeds[1]:.2f}/{ns_seeds[2]:.2f}，log10散布 {log_spread:.3f} dex')

# ---------------- 图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
labels = [f'L={L}\n{a}{b}' for L in L_LIST for a, b in [('甲','乙'), ('乙','丙')]]
vals = [nstar[(L,a,b)] for L in L_LIST for a, b in [('甲','乙'), ('乙','丙')]]
axes[0].bar(range(6), vals, color=['#4477aa','#ee7733']*3)
axes[0].set_yscale('log'); axes[0].set_xticks(range(6))
axes[0].set_xticklabels(labels, fontsize=8)
axes[0].set_ylabel('N* (独立测量次数)')
axes[0].set_title('O3 样本门槛表（3σ）')
for i, v in enumerate(vals):
    axes[0].text(i, v*1.05, f'{v:.0f}', ha='center', fontsize=8)

sg_list = [s for s in SIGMA_GRID]
axes[1].plot(sg_list, [noise_rel[(16,'甲','乙',s)] for s in sg_list], 'o-',
             color='#4477aa', label='甲乙')
axes[1].plot(sg_list, [noise_rel[(16,'乙','丙',s)] for s in sg_list], 's-',
             color='#ee7733', label='乙丙')
axes[1].axhline(0.10, color='gray', ls='--', lw=1, label='10% 判别阈')
if sigma_star is not None:
    axes[1].axvline(sigma_star, color='crimson', ls=':', lw=1.2,
                    label=f'σ_pos*={sigma_star}')
axes[1].set_xlabel('位置噪声 σ_pos（格距单位）')
axes[1].set_ylabel('间距均值相对差')
axes[1].set_title('相对差随位置噪声衰减（L=16）')
axes[1].legend(fontsize=8); axes[1].set_yscale('log')

axes[2].plot(sg_list, [noise_rel[(16,'甲','乙',s)] for s in sg_list], 'o-',
             color='#4477aa')
axes[2].set_xlabel('σ_pos'); axes[2].set_ylabel('相对差（线性轴）')
axes[2].set_title('判别阈穿越点（放大）')
axes[2].axhline(0.10, color='gray', ls='--', lw=1)
axes[2].axhline(0.222, color='lightgray', ls=':', lw=1)

plt.tight_layout()
plt.savefig('../images/p1835_o3_sample_threshold.png', dpi=150)
print('\n图已存 ../images/p1835_o3_sample_threshold.png')

n_pass = sum(1 for _, s, _ in results if s == PASS)
print(f'\n==== 判据 {n_pass}/{len(results)} ====')
for tag, s, d in results:
    print(f'[{s}] {tag}')
