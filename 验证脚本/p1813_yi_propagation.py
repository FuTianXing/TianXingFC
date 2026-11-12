# -*- coding: utf-8 -*-
r"""p1813_yi_propagation.py

判据第 1813 号：候选乙（成核邻域传播）的传播签名判据化。

对象：乙的机制签名不是「簇内时间极差有上界 w/v」，而是「同一次成核内，
升格时刻与到种子点距离成线性关系，斜率 = w/v」。甲（每格点独立指数时钟）
与丙（窗口驱动平移指数）的时间与距离独立，斜率≈0、R^2≈0。

对象类型前置：
  乙的线性签名是「构型判据」（模型定义式 t = t0 + (w/v)*d），Y1 属构造确认，
  单独 PASS 是定义重言，不含物理信息；甲/丙的零相关是「状态描述」，由统计给出。
  整轮判据力由 Y2/Y3/Y4 的否定面、Y6 的恒真对照与 Y7 的多档扫描承载。

判据（先立后判）：
  Y1 乙的斜率 = w/v = 3（相对偏差 < 1%），R^2 > 0.999，r > 0.999【构造确认】
  Y2 甲的 |r| 中位数 < 0.1，R^2 中位数 < 0.05（400 次实现）
  Y3 丙同 Y2
  Y4 区分度：乙与甲/丙的 R^2 中位数差 > 0.9
  Y5 标度：斜率 = w/v 随 (w,v) 四组变化（偏差 < 1%）
  Y6 恒真对照：把乙的时间标签随机重排后 R^2 中位数 < 0.05（判据量敏感）
  Y7 多档扫描：L=8/16/32 三档，乙与甲的 R^2 中位数差均 > 0.9

冒烟：
  S1 乙的构造恒等式 t - t0 = (w/v)*d 逐点成立（max 偏差 < 1e-9）
  S2 甲的时间-距离相关系数中位数 |r| < 0.1
  S3 复现第 536 号登记读数：L=8 间距均值 甲 4.46、乙 3.40（同 SEED）

可逆性等级：判据稳健（乙签名是解析构造，甲/丙零相关是统计量，
换种子只改散布不改结论；Y6/Y7 已验判据量敏感性与跨档稳定性）。
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

SEED = 20261002
GAMMA_NUC = 1e-2
W_NUC = 3.0
V_PROP = 1.0
P_RATE = 0.05
GAMMA_MM = 1e-2
GAMMA_COH = (P_RATE + P_RATE**2)*GAMMA_MM/np.sqrt(2.0)
COH_THRESH = 0.5
T_WIN = (1.0/COH_THRESH**2 - 1.0)/(2.0*GAMMA_COH)

RESULTS = []


def report(tag, ok, detail=''):
    RESULTS.append((tag, bool(ok), detail))
    print(('[PASS] ' if ok else '[FAIL] ') + tag + '  ' + detail)


def cand_jia(L, n_impl, rng):
    return rng.exponential(1.0/GAMMA_NUC, size=(n_impl, L*L))


def cand_yi(L, n_impl, rng, w=W_NUC, v=V_PROP):
    out = np.zeros((n_impl, L*L))
    t_lat = w/v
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


def dmap(L, center):
    """center 是格点 flatten index（i*L+j），故种子坐标 sx=center//L、sy=center%L。

    cand_yi 构造时把 seed 记成 (seed%L, seed//L) 并放到 (ix,iy) 上，
    于是真实种子格点 index = sx*L+sy；反解即得上面的拆法。
    若误写 (center%L, center//L)，距离场相对构造转置，S1 与 Y1 同时判否。
    """
    ix, iy = np.meshgrid(np.arange(L), np.arange(L), indexing='ij')
    sx, sy = center // L, center % L
    return np.sqrt((ix-sx)**2 + (iy-sy)**2).ravel()


def regress(tv, L, n_ev=200):
    """单次实现：取前 n_ev 事件，对 (d, dt) 做线性回归，返回斜率、R^2、相关系数 r。"""
    order = np.argsort(tv)[:n_ev]
    center = int(order[0])
    d = dmap(L, center)[order]
    dt = tv[order] - tv[order[0]]
    if np.ptp(d) == 0 or np.ptp(dt) == 0:
        return 0.0, 0.0, 0.0
    A = np.polyfit(d, dt, 1)
    pred = np.polyval(A, d)
    ss_res = float(np.sum((dt-pred)**2))
    ss_tot = float(np.sum((dt-dt.mean())**2))
    r2 = 1.0 - ss_res/ss_tot if ss_tot > 0 else 0.0
    r = float(np.corrcoef(d, dt)[0, 1])
    return float(A[0]), r2, r


def batch(fn, L, n_impl=400, n_ev=200, **kw):
    rng = np.random.default_rng(SEED + L)
    tf = fn(L, n_impl, rng, **kw)
    slopes, r2s, rs = [], [], []
    for m in range(n_impl):
        s, r2, r = regress(tf[m], L, n_ev=n_ev)
        slopes.append(s)
        r2s.append(r2)
        rs.append(r)
    return np.array(slopes), np.array(r2s), np.array(rs)


def reproduce_s2_l8():
    """逐字复现 4p6_s2.py 的 rng 消耗顺序与 stats_of 口径（只取 tf[0] 的前 200 事件）。"""
    rng = np.random.default_rng(SEED)
    N_IMPL = 400
    # 甲 L=8/16/32 依次消耗
    tf_jia8 = rng.exponential(1.0/GAMMA_NUC, size=(N_IMPL, 8*8))
    rng.exponential(1.0/GAMMA_NUC, size=(N_IMPL, 16*16))
    rng.exponential(1.0/GAMMA_NUC, size=(N_IMPL, 32*32))
    # 乙 L=8：400 次实现，每次 seed_pt + t0
    tf_yi8 = np.zeros((N_IMPL, 8*8))
    ix, iy = np.meshgrid(np.arange(8), np.arange(8), indexing='ij')
    for m in range(N_IMPL):
        seed_pt = rng.integers(0, 64)
        sx, sy = seed_pt % 8, seed_pt // 8
        t0 = rng.exponential(1.0/GAMMA_NUC)
        tf_yi8[m] = (t0 + (W_NUC/V_PROP)*np.sqrt((ix-sx)**2+(iy-sy)**2)).ravel()

    def stats_of(tf, L, n_ev=200):
        tv = tf[0]
        order = np.argsort(tv)[:n_ev]
        xs = (order % L).astype(float); ys = (order // L).astype(float)
        pts = np.stack([xs, ys], axis=1)
        d = np.sqrt(((pts[1:]-pts[:-1])**2).sum(axis=1))
        return float(np.mean(d))
    return stats_of(tf_jia8, 8), stats_of(tf_yi8, 8)


print('=== 冒烟检查 ===')
L0 = 8
rng_s = np.random.default_rng(SEED)
tf_yi = cand_yi(L0, 2, rng_s)
# S1 构造恒等式：t - t0 = (w/v) * d
ok_s1 = True
resid_all = []
for m in range(2):
    tv = tf_yi[m]
    i0 = int(np.argmin(tv))
    d = dmap(L0, i0)
    resid = float(np.max(np.abs((tv - tv[i0]) - (W_NUC/V_PROP)*d)))
    resid_all.append(resid)
    ok_s1 = ok_s1 and (resid < 1e-9)   # 浮点残差 ~1e-15，容差取机器精度量级
report('S1 乙的构造恒等式 t-t0=(w/v)d', ok_s1, 'max 残差 = %.1e' % max(resid_all))

s_jia, r2_jia, r_jia = batch(cand_jia, 16)
s_yi, r2_yi, r_yi = batch(cand_yi, 16)
s_bing, r2_bing, r_bing = batch(cand_bing, 16)

# S2 甲的 |r| 中位数
r_med = float(np.median(np.abs(r_jia)))
report('S2 甲的时间-距离 |r| 中位数', r_med < 0.1, '|r| = %.4f' % r_med)

# S3 复现第 536 号 L=8 间距均值
m_jia8, m_yi8 = reproduce_s2_l8()
ok_s3 = abs(m_jia8-4.46) < 0.1 and abs(m_yi8-3.40) < 0.1
report('S3 复现第 536 号 L=8 间距均值', ok_s3,
       '甲 %.2f（登记 4.46）、乙 %.2f（登记 3.40）' % (m_jia8, m_yi8))

print('=== 判据 ===')
# Y1 乙的斜率与 R^2
s_yi_med = float(np.median(s_yi))
r2_yi_med = float(np.median(r2_yi))
r_yi_med = float(np.median(r_yi))
ok_y1 = (abs(s_yi_med - W_NUC/V_PROP)/(W_NUC/V_PROP) < 0.01) and (r2_yi_med > 0.999) and (r_yi_med > 0.999)
report('Y1 乙斜率=w/v=3、R^2>0.999、r>0.999', ok_y1,
       '斜率 %.6f、R^2 %.6f、r %.6f' % (s_yi_med, r2_yi_med, r_yi_med))

# Y2 甲：斜率散布大（时间量级 1/gamma=100 对距离 ~10），故判据量取相关系数
r2_jia_med = float(np.median(r2_jia)); r_jia_abs = float(np.median(np.abs(r_jia)))
ok_y2 = (r_jia_abs < 0.1) and (r2_jia_med < 0.05)
report('Y2 甲 |r| 中位数<0.1 且 R^2<0.05', ok_y2,
       '|r| %.4f、R^2 %.4f（斜率中位数 %.2f 只作参考）' % (r_jia_abs, r2_jia_med, float(np.median(s_jia))))

# Y3 丙
r2_bing_med = float(np.median(r2_bing)); r_bing_abs = float(np.median(np.abs(r_bing)))
ok_y3 = (r_bing_abs < 0.1) and (r2_bing_med < 0.05)
report('Y3 丙 |r| 中位数<0.1 且 R^2<0.05', ok_y3,
       '|r| %.4f、R^2 %.4f' % (r_bing_abs, r2_bing_med))

# Y4 区分度
gap = min(r2_yi_med - r2_jia_med, r2_yi_med - r2_bing_med)
ok_y4 = gap > 0.9
report('Y4 R^2 中位数差 >0.9', ok_y4, '最小差 %.4f' % gap)

# Y5 标度：斜率 = w/v
grid = [(3.0, 1.0), (6.0, 1.0), (3.0, 2.0), (6.0, 2.0)]
sc = []
ok_y5 = True
for w, v in grid:
    s, _, _ = batch(cand_yi, 16, n_impl=100, w=w, v=v)
    sm = float(np.median(s))
    rel = abs(sm - w/v)/(w/v)
    sc.append((w, v, sm, rel))
    ok_y5 = ok_y5 and (rel < 0.01)
report('Y5 斜率=w/v 四组标度', ok_y5,
       '; '.join('w%.0f v%.0f -> %.3f (rel %.1e)' % (w, v, sm, rel) for w, v, sm, rel in sc))

# Y6 恒真对照：把乙的时间标签随机重排，线性签名应消失
def shuffled_regress(L, n_impl=100, n_ev=200):
    rng = np.random.default_rng(SEED + 500 + L)
    tf = cand_yi(L, n_impl, rng)
    vals = []
    for m in range(n_impl):
        tv = tf[m].copy()
        rng.shuffle(tv)
        _, r2, _ = regress(tv, L, n_ev=n_ev)
        vals.append(r2)
    return float(np.median(vals))

r2_shuf = shuffled_regress(16)
ok_y6 = r2_shuf < 0.05
report('Y6 恒真对照：乙时间标签重排后 R^2<0.05', ok_y6,
       '重排后 R^2 中位数 %.4f，原值 %.4f' % (r2_shuf, r2_yi_med))

# Y7 多档扫描：三档上区分度都成立
scan = []
ok_y7 = True
for L in [8, 16, 32]:
    _, r2_j, _ = batch(cand_jia, L, n_impl=150)
    _, r2_y, _ = batch(cand_yi, L, n_impl=150)
    gap_L = float(np.median(r2_y) - np.median(r2_j))
    scan.append((L, gap_L))
    ok_y7 = ok_y7 and (gap_L > 0.9)
report('Y7 多档扫描 L=8/16/32 区分度均>0.9', ok_y7,
       '; '.join('L=%d -> %.4f' % (L, g) for L, g in scan))

print('=== 汇总 ===')
n_pass = sum(1 for _, ok, _ in RESULTS if ok)
print('%d/%d 通过' % (n_pass, len(RESULTS)))

# 出图
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
# 乙的斜率是解析常数（数值散布 ~1e-15），40 个等宽 bin 会报「数据范围过小」；
# 对乙以竖线标出常数位置，甲、丙仍画直方图。
lo, hi = float(np.min(np.concatenate([s_jia, s_bing]))), float(np.max(np.concatenate([s_jia, s_bing])))
ax.hist(s_jia, bins=40, range=(lo, hi), alpha=0.6, label='甲', color='#4C78A8')
ax.hist(s_bing, bins=40, range=(lo, hi), alpha=0.6, label='丙', color='#F58518')
ax.axvline(s_yi_med, color='#54A24B', lw=2.5, label='乙（常数 %.2f）' % s_yi_med)
ax.set_xlabel('Δt–d 回归斜率'); ax.set_ylabel('实现数'); ax.legend(); ax.set_title('(a) 斜率分布（L=16）')

ax = axes[1]
ax.hist(r2_jia, bins=40, range=(0, 1), alpha=0.6, label='甲', color='#4C78A8')
ax.hist(r2_bing, bins=40, range=(0, 1), alpha=0.6, label='丙', color='#F58518')
ax.axvline(r2_yi_med, color='#54A24B', lw=2.5, label='乙（常数 %.4f）' % r2_yi_med)
ax.set_xlabel('R^2'); ax.set_ylabel('实现数'); ax.legend(); ax.set_title('(b) 拟合优度分布（L=16）')

ax = axes[2]
xs = [w/v for w, v, _, _ in sc]
ys = [sm for _, _, sm, _ in sc]
ax.plot([0, 7], [0, 7], 'k--', lw=1, label='y = w/v')
ax.scatter(xs, ys, s=60, color='#54A24B', zorder=3)
for x, y in zip(xs, ys):
    ax.annotate('(%.1f, %.2f)' % (x, y), (x, y), textcoords='offset points', xytext=(6, -10), fontsize=8)
ax.set_xlabel('w/v'); ax.set_ylabel('实测斜率'); ax.legend(); ax.set_title('(c) 标度检验')

plt.tight_layout()
out = os.path.join('images', 'p1813_yi_propagation.png')
plt.savefig(out, dpi=150)
print('图已存：' + out)
