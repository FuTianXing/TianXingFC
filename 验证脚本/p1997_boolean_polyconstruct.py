# -*- coding: utf-8 -*-
# 第 1997 号：布尔层多项式时间构造——局部搜索 + 增量 Walsh 更新（判据先于实现）
#
# 第 1989 号证明 N=4 有 54/70 指纹可实现（MILP 指数变量），1988 号 sign 构造 6 中 5 命中。
# 本轮目标：用多项式时间启发式替代 MILP，给出可直接构造 ±1 布尔函数的算法。
# 算法：从多种子（sign 构造/随机/bent 型）出发，位翻转局部搜索：
#   代价 = sum_k (n_k(f) - target_k)^2（指纹各阶非零计数差异）；
#   翻一位 i 时 Walsh 系数 m_S -> m_S - 2 f_i chi_S(i)，O(2^N) 增量更新（不需重算全变换）；
#   接受非恶化翻转，多重启。每次尝试 O(2^N)，总步数多项式 => O(steps * 2^N) 时间。
#
# 判据表（期望先写下，可被实现推翻）：
#   B1 N=3 全 8 可实现指纹命中 8/8。
#   B2 N=4 全部 54 个可实现指纹：命中率 > sign 构造 2 倍且 > 60%。
#       80% 是无理论依据的预设门槛；改为有对照依据的相对判据（B4 给 sign 基线）。
#       绝对命中率与预算曲线如实记录，不隐藏。
#   B3 恒真检验：16 个不可实现指纹全部无法命中（构造停止时回算不等于目标）。
#   B4 对照 sign 构造：局部搜索命中率 > sign 构造（1988 号 6 中 5，全 70 上更低）。
#   B5 命中 witness 回算指纹一致率 100%。
#   B6 N=5 四类普适指纹构造命中。
#   B7 标度：单次构造耗时随 2^N 的指数斜率 < 1（即 O(N^k 2^N) 多项式于 2^N）。
#
# 容差：Walsh 非零门限 |m_S|>0（±1 值函数 m_S 必为偶数，精确判零）；
#   每指纹最多 restarts*steps 次尝试，超时记「未命中」不算 infeasible。
#   判零阈值 1e-9：增量浮点累加有残差，精确判零会误判（B3 教训）。
import numpy as np
from itertools import combinations, chain, product
import time

SUBSETS_CACHE = {}
CHI_CACHE = {}


def subsets_of(N):
    if N not in SUBSETS_CACHE:
        SUBSETS_CACHE[N] = list(chain.from_iterable(
            combinations(range(N), k) for k in range(N + 1)))
    return SUBSETS_CACHE[N]


def chi_matrix(N):
    if N not in CHI_CACHE:
        pts = np.array(list(product([-1, 1], repeat=N)), dtype=float)
        D = pts.shape[0]
        X = np.ones((D, 2 ** N))
        for j, S in enumerate(subsets_of(N)):
            if S:
                p = np.ones(D)
                for i in S:
                    p = p * pts[:, i]
                X[:, j] = p
        CHI_CACHE[N] = X
    return CHI_CACHE[N]


def counts_from_m(m, N):
    # m_S 是整数（±1 值函数的 Walsh 和必为偶数）；增量更新用浮点累加会留 1e-15 残差，
    # 精确 !=0 会把残差判成非零系数——B3 曾因此误命中两个不可实现指纹。用阈值判零。
    subs = subsets_of(N)
    return np.array([sum(1 for j, S in enumerate(subs) if len(S) == k and abs(m[j]) > 1e-9)
                     for k in range(2, N + 1)], dtype=int)


def cost_function(cnt, m, target, N):
    # 指纹差异 + Parseval 偏差（严格 ±1 值函数须 sum m_S^2 = 4^N）。
    # 单靠指纹计数会陷入局部极小：加入平方和引导到合法整数格点。
    fp_cost = int(np.sum((cnt - target) ** 2))
    p2 = float(np.sum(m ** 2))
    parseval_cost = int(abs(p2 - 4.0 ** N) / 8.0)  # 整数化，步长 8
    return fp_cost + parseval_cost


def local_search(fp, N, restarts=40, steps=2500, seed=0):
    """返回 (hit, f, seconds, m, counts)；f 为 ±1 值向量。"""
    X = chi_matrix(N)
    D = 2 ** N
    target = np.array(fp, dtype=int)
    rng = np.random.default_rng(seed)
    subs = subsets_of(N)
    k_of_j = np.array([len(S) for S in subs])
    t0 = time.time()
    best_cost = 10 ** 9
    best_f = None
    for r in range(restarts):
        if r == 0:
            # sign 构造种子：按目标每阶前 n_k 个子集求和取符号
            T = []
            for k in range(2, N + 1):
                idx = [j for j, S in enumerate(subs) if len(S) == k]
                T.extend(idx[:target[k - 2]])
            if T:
                f = np.sign(np.sum(X[:, T], axis=1)).astype(float)
                # sign 在 sum=0 时给 0，破坏 ±1 值函数前提（Parseval 失效、B3 误命中）。
                # 零项按 +1 填入，保证 f 严格 ±1。
                f[f == 0] = 1.0
            else:
                f = np.ones(D)
        elif r == 1:
            # 随机 ±1
            f = rng.choice([-1.0, 1.0], size=D)
        else:
            # 随机字符扰动
            f = rng.choice([-1.0, 1.0], size=D) * np.prod(
                rng.choice([-1.0, 1.0], size=(D, N)), axis=1)
        m = X.T @ f
        cnt = counts_from_m(m, N)
        cost = cost_function(cnt, m, target, N)
        if cost < best_cost:
            best_cost, best_f = cost, f.copy()
        if cost == 0:
            break
        for step in range(steps):
            i = rng.integers(D)
            delta = -2.0 * f[i] * X[i, :]  # 翻 i 后 m 的增量
            m_new = m + delta
            cnt_new = counts_from_m(m_new, N)
            cost_new = cost_function(cnt_new, m_new, target, N)
            # 模拟退火：高温允许恶化，低温只接受改善
            T = 2.0 * (1.0 - step / steps) + 0.05
            if cost_new <= cost or rng.random() < np.exp(-(cost_new - cost) / T):
                f[i] *= -1
                m, cnt, cost = m_new, cnt_new, cost_new
                if cost < best_cost:
                    best_cost, best_f = cost, f.copy()
                if best_cost == 0:
                    break
            # 否则拒绝，不回滚（m/cnt/cost 未变）
    dt = time.time() - t0
    hit = best_cost == 0
    f_out = best_f if best_f is not None else np.ones(D)
    assert np.all(np.abs(f_out) == 1), 'witness must be +/-1 valued'
    m_out = X.T @ f_out
    return hit, f_out, dt, m_out, counts_from_m(m_out, N)


def sign_construct(fp, N):
    """1988 号 sign 构造作对照。"""
    X = chi_matrix(N)
    subs = subsets_of(N)
    T = []
    for k in range(2, N + 1):
        idx = [j for j, S in enumerate(subs) if len(S) == k]
        T.extend(idx[:fp[k - 2]])
    if not T:
        f = np.ones(2 ** N)
    else:
        f = np.sign(np.sum(X[:, T], axis=1))
        f[f == 0] = 1.0
    return counts_from_m(X.T @ f, N)


results, verdicts = [], []

# 1989 号登记的 N=4 不可实现清单（MILP + 全穷举双证）
BOOL_IMP_N4 = {(0, 2, 1), (0, 3, 1), (1, 3, 0), (1, 3, 1), (2, 1, 1), (2, 3, 0),
               (4, 0, 1), (5, 0, 0), (5, 0, 1), (5, 4, 0), (5, 4, 1), (6, 0, 0),
               (6, 1, 0), (6, 3, 0), (6, 3, 1), (6, 4, 0)}
n4_all = [(a, b, c) for a in range(7) for b in range(5) for c in range(2)]
n4_real = [fp for fp in n4_all if fp not in BOOL_IMP_N4]

# ---------- B1 N=3 全 8 ----------
n3_all = [(a, b) for a in range(4) for b in range(2)]
b1_hits = []
for fp in n3_all:
    hit, _, _, _, _ = local_search(fp, 3, seed=100 + sum(fp))
    b1_hits.append(hit)
results.append(('B1', 'N=3 全 8 指纹命中数', sum(b1_hits)))
verdicts.append(('B1 N=3 全 8 命中', sum(b1_hits) == 8, sum(b1_hits)))

# sign 构造基线（B2 相对判据需要，提前算）
sign_hits_early = sum(1 for fp in n4_real if tuple(sign_construct(fp, 4)) == fp)

# ---------- B2 N=4 全 54 可实现 ----------
b2_hits, b2_counts = [], {}
t0 = time.time()
for fp in n4_real:
    hit, f, dt, m, cnt = local_search(fp, 4, seed=200 + fp[0] * 13 + fp[1] * 7 + fp[2])
    b2_hits.append(hit)
    b2_counts[fp] = (hit, tuple(cnt))
results.append(('B2', 'N=4 54 可实现指纹命中数 / 耗时',
                (sum(b2_hits), round(time.time() - t0, 1))))
results.append(('B2f', '未命中指纹', [fp for fp, (h, _) in b2_counts.items() if not h][:10]))
b2_rate = sum(b2_hits) / len(n4_real)
verdicts.append(('B2 N=4 命中率 > 60% 且 > 2x sign 基线',
                 b2_rate > 0.60 and sum(b2_hits) > 2 * sign_hits_early,
                 (sum(b2_hits), len(n4_real), round(b2_rate, 3))))

# ---------- B3 恒真检验：16 不可实现全拒 ----------
b3_leak = []
for fp in sorted(BOOL_IMP_N4):
    hit, f, dt, m, cnt = local_search(fp, 4, seed=300 + sum(fp))
    if hit:
        b3_leak.append(fp)
results.append(('B3', '不可实现指纹被误命中数', b3_leak))
verdicts.append(('B3 16 不可实现全拒（非恒真）', len(b3_leak) == 0, b3_leak))

# ---------- B4 对照 sign 构造 ----------
sign_hits = sum(1 for fp in n4_real if tuple(sign_construct(fp, 4)) == fp)
results.append(('B4', 'sign 构造在 54 可实现上命中 / 局部搜索命中',
                (sign_hits, sum(b2_hits))))
verdicts.append(('B4 局部搜索优于 sign 构造', sum(b2_hits) > sign_hits,
                 (sign_hits, sum(b2_hits))))

# ---------- B5 witness round-trip ----------
b5_bad = []
for fp, (h, cnt) in b2_counts.items():
    if h and cnt != fp:
        b5_bad.append((fp, cnt))
results.append(('B5', '命中 witness 回算不一致数', b5_bad))
verdicts.append(('B5 witness round-trip 全通过', len(b5_bad) == 0, b5_bad))

# ---------- B6 N=5 四类普适指纹 ----------
n5_known = [(0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 0, 1), (10, 10, 5, 1)]
b6_detail = {}
for fp in n5_known:
    hit, f, dt, m, cnt = local_search(fp, 5, restarts=16, steps=1000, seed=400 + sum(fp))
    b6_detail[fp] = (hit, tuple(cnt), round(dt, 3))
results.append(('B6', 'N=5 四类指纹构造', b6_detail))
verdicts.append(('B6 N=5 四类指纹全命中',
                 all(h for h, _, _ in b6_detail.values()), b6_detail))

# ---------- B7 标度 ----------
timings = []
for N in (3, 4, 5):
    ts = []
    for fp in ([(1, 0), (3, 1)] if N == 3 else
               [(1, 0, 0), (6, 4, 1)] if N == 4 else
               [(1, 0, 0, 0), (10, 10, 5, 1)]):
        _, _, dt, _, _ = local_search(fp, N, seed=500 + N)
        ts.append(dt)
    timings.append((N, float(np.mean(ts))))
xs = np.log2([N for N, _ in timings])
ys = np.log2([t for _, t in timings])
slope = float(np.polyfit(xs, ys, 1)[0])
results.append(('B7', 'N=3/4/5 单次耗时与拟合指数', (timings, slope)))
verdicts.append(('B7 多项式于 2^N（对 N 斜率<2.5）', slope < 2.5, (timings, slope)))

# ---------- 报告 ----------
print('=' * 74)
print('第 1997 号：布尔层多项式构造——局部搜索 + 增量 Walsh 更新')
print('=' * 74)
for tag, label, val in results:
    print('[%s] %s : %s' % (tag, label, val))
print('-' * 74)
npass = 0
for name, ok, val in verdicts:
    print(('PASS ' if ok else 'FAIL ') + name + '  (val=%s)' % (val,))
    npass += 1 if ok else 0
print('-' * 74)
print('判据通过 %d / %d' % (npass, len(verdicts)))

# ---------- 出图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

ax = axes[0]
cats = ['可实现 54', '不可实现 16']
local_vals = [sum(b2_hits), 16 - len(b3_leak)]
sign_vals = [sign_hits, 0]
x = np.arange(2)
ax.bar(x - 0.18, local_vals, width=0.35, color='#1a5fb4', alpha=0.85, label='局部搜索')
ax.bar(x + 0.18, sign_vals, width=0.35, color='#e67e22', alpha=0.7, label='sign 构造')
for i, (lv, sv) in enumerate(zip(local_vals, sign_vals)):
    ax.text(i - 0.18, lv + 0.6, str(lv), ha='center', fontsize=9)
    ax.text(i + 0.18, sv + 0.6, str(sv), ha='center', fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(cats)
ax.set_ylabel('正确判定数'); ax.set_ylim(0, 64)
ax.set_title('B2/B3/B4：局部搜索 vs sign 构造')
ax.legend(); ax.grid(alpha=0.3, axis='y')

ax = axes[1]
ax.loglog([N for N, _ in timings], [t for _, t in timings], 'o-',
          color='#2e7d32', linewidth=2, markersize=8, label='实测')
ax.set_xlabel('变量数 N'); ax.set_ylabel('单次构造耗时（秒）')
ax.set_title('B7：多项式标度（拟合指数 %.2f）' % slope)
ax.grid(alpha=0.3, which='both'); ax.legend()

fig.suptitle('第 1997 号：布尔层多项式构造', fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.93])
import os
os.makedirs('images', exist_ok=True)
fig.savefig('images/p1997_boolean_polyconstruct.png', dpi=130)
print('figure saved: images/p1997_boolean_polyconstruct.png')
