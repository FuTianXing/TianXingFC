# -*- coding: utf-8 -*-
# 第 1989 号：大 N 指纹反演的精确整数规划算法——可实现性严格判定（判据先于实现）
#
# 第 1988 号用穷举（N=3 完备）与 sign 构造（N=4 命中 5/6）两条路；后者一例未命中
# (3,1,0)->(3,3,1)，无法区分「构造法局限」与「指纹层真不可实现」。本轮用完全 MILP
# formulation 严格判定：给定指纹 (n_2..n_N)，是否存在 ±1 值函数 f 使 Walsh 谱每阶
# k 恰有 n_k 个非零系数。
#
# formulation（变量 y_x∈{-1,1}, z_S∈{0,1}, w_S∈{0,1}）：
#   m_S = Σ_x chi_S(x) y_x，必为偶数；z_S=1 表示 m_S≠0，w_S 表示 m_S 的符号；
#   -M z_S <= m_S <= M z_S（z=0 则 m=0）；
#   m_S >= 2z_S - M(1-w_S) - M(1-z_S)（z=1,w=1 则 m_S>=2）；
#   m_S <= -2z_S + M w_S + M(1-z_S)（z=1,w=0 则 m_S<=-2）；
#   每阶 Σ_{|S|=k} z_S = n_k；Parseval Σ m_S^2 = 4^N 对 ±1 值 f 自动成立。
#   |S|<=1 的 z_S 自由（与 1988 号同模型，不加强制）。
#
# 判据表（期望先写下，可被实现推翻）：
#   P1 formulation 冒烟/恒真检验：N=3 已知 8 指纹全可行且回算一致；
#       不可能指纹 (n2=4,n3=0)（N=3 时 C(3,2)=3）必须 infeasible。
#   P2 round-trip 精确性：N=3/4/5 代表指纹，整数回算指纹一致率 100%，Parseval 精确。
#   P3 N=4 全 70 种指纹严格判定：记录可实现数；=70 支持指纹层全可实现，<70 则发现新边界；
#       重点裁决 1988 号 sign 未命中案例 (3,1,0)。
#   P4 N=5 代表指纹判定：含四类已知指纹 N=5 形态，记录可行数与求解时间。
#   P5 协议稳定性：两种 big-M（M=2^(N+1) 与 M=2^(N+2)）对同一批指纹判定一致率 100%。
#
# 容差：MILP 精确求解，整数回算零容差；求解器 time_limit 30 秒，超时记「未判定」不算 infeasible。
# 复杂度诚实边界：变量数 3·2^N 为指数，本算法是精确判定框架而非多项式时间算法。
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from itertools import combinations, chain
import time

SUBSETS_CACHE = {}


def subsets_of(N):
    if N not in SUBSETS_CACHE:
        SUBSETS_CACHE[N] = list(chain.from_iterable(
            combinations(range(N), k) for k in range(N + 1)))
    return SUBSETS_CACHE[N]


def chi_matrix(N):
    # (D, D) 矩阵，行 = 点 x，列 = 子集 S，X[x,j] = prod_{i in S} x_i
    pts = np.array(list(__import__('itertools').product([-1, 1], repeat=N)), dtype=float)
    D = pts.shape[0]
    X = np.ones((D, 2 ** N))
    for j, S in enumerate(subsets_of(N)):
        if S:
            p = np.ones(D)
            for i in S:
                p = p * pts[:, i]
            X[:, j] = p
    return X


def solve_fingerprint(fp, N, M_factor=2, time_limit=30.0):
    # fp: (n_2, ..., n_N)；返回 dict(status, y, m, z, seconds)
    # 变量用 b_x∈{0,1}（y_x=2b_x-1 严格 ±1 值），避免 y 取 0 破坏 Parseval。
    # big-M 必须 > max|m_S| + 2：常数函数 f≡1 给 m_∅=D，故 M>=D+2，取 M=2D。
    # M=D 会把 (0,0) 常数指纹误判为 infeasible（协议伪影，见注记过程记录）。
    X = chi_matrix(N)
    D = 2 ** N
    M = M_factor * D
    subs = subsets_of(N)
    nv = 3 * D
    bi = lambda x: x
    zi = lambda j: D + j
    wi = lambda j: 2 * D + j

    A, lb, ub = [], [], []

    def add(coeffs, lo, hi):
        row = np.zeros(nv)
        for idx, val in coeffs:
            row[idx] += val
        A.append(row)
        lb.append(lo)
        ub.append(hi)

    for j, S in enumerate(subs):
        col = 2.0 * X[:, j]  # m_S = sum(col_x * b_x) - o_S
        oS = float(D) if len(S) == 0 else 0.0
        # m_S - M z_S <= 0  ->  sum(col b) - M z <= oS
        add([(bi(x), col[x]) for x in range(D)] + [(zi(j), -M)], -np.inf, oS)
        # -m_S - M z_S <= 0  ->  -sum(col b) - M z <= -oS
        add([(bi(x), -col[x]) for x in range(D)] + [(zi(j), -M)], -np.inf, -oS)
        # -m_S + (2+M)z + M w <= 2M  ->  -sum(col b) + (2+M)z + M w <= 2M - oS
        add([(bi(x), -col[x]) for x in range(D)] + [(zi(j), 2 + M), (wi(j), M)], -np.inf, 2.0 * M - oS)
        # m_S + (2+M)z - M w <= M  ->  sum(col b) + (2+M)z - M w <= M + oS
        add([(bi(x), col[x]) for x in range(D)] + [(zi(j), 2 + M), (wi(j), -M)], -np.inf, M + oS)

    # 每阶指纹约束
    for k in range(2, N + 1):
        idx = [j for j, S in enumerate(subs) if len(S) == k]
        add([(zi(j), 1.0) for j in idx], float(fp[k - 2]), float(fp[k - 2]))

    c = np.zeros(nv)
    integrality = np.ones(nv)
    bounds = Bounds(np.zeros(nv), np.ones(nv))  # b,z,w∈{0,1}
    cons = LinearConstraint(np.array(A), np.array(lb), np.array(ub))
    t0 = time.time()
    res = milp(c, integrality=integrality, bounds=bounds, constraints=cons,
               options={'time_limit': time_limit, 'mip_rel_gap': 0.0})
    dt = time.time() - t0
    status = 'infeasible' if res.status == 2 else ('timeout' if res.status == 1 else
             ('ok' if res.status == 0 else 'other:' + str(res.status)))
    out = {'status': status, 'seconds': dt, 'res': res}
    if status == 'ok':
        b = np.rint(res.x[:D]).astype(int)
        y = 2 * b - 1
        m = (X.T @ y).astype(int)
        got = tuple(sum(1 for j, S in enumerate(subs) if len(S) == k and m[j] != 0)
                    for k in range(2, N + 1))
        out.update(y=y, b=b, m=m, got=got, parseval=int(np.sum(m ** 2)))
    return out


def fingerprint_from_y(y, N):
    X = chi_matrix(N)
    m = (X.T @ np.asarray(y, dtype=int)).astype(int)
    subs = subsets_of(N)
    return tuple(sum(1 for j, S in enumerate(subs) if len(S) == k and m[j] != 0)
                 for k in range(2, N + 1)), m


results, verdicts = [], []

# ---------- P1 冒烟与恒真检验 ----------
known_n3 = [(0, 0), (1, 0), (0, 1), (3, 1)]
all_n3 = [(a, b) for a in range(4) for b in range(2)]
p1_ok, p1_detail = True, {}
for fp in all_n3:
    r = solve_fingerprint(fp, 3)
    p1_detail[fp] = r['status'] + ('' if r['status'] != 'ok' else ('->' + str(r['got'])))
    if r['status'] != 'ok' or r['got'] != fp:
        p1_ok = False
results.append(('P1', 'N=3 八指纹 MILP 判定', p1_detail))
verdicts.append(('P1 八指纹全可行且回算一致', p1_ok, sum(1 for v in p1_detail.values() if v.startswith('ok'))))

# 恒真检验：不可能指纹
imp = solve_fingerprint((4, 0), 3)
imp2 = solve_fingerprint((0, 2), 3)
r3_impossible = (imp['status'] == 'infeasible' and imp2['status'] == 'infeasible')
results.append(('P1b', '不可能指纹 (4,0)/(0,2) 判定', (imp['status'], imp2['status'])))
verdicts.append(('P1b 不可能指纹被拒（非恒真）', r3_impossible, (imp['status'], imp2['status'])))

# 冒烟：解析恒等式（±1 值函数 Parseval 精确）
r_example = solve_fingerprint((1, 0), 3)
smoke_parseval = r_example['status'] == 'ok' and r_example['parseval'] == 4 ** 3
results.append(('P1c', 'Parseval 恒等式 m^2 和', r_example.get('parseval', None)))
verdicts.append(('P1c Parseval=4^N 精确', smoke_parseval, r_example.get('parseval', None)))

# ---------- P2 代表指纹 round-trip ----------
rep = {
    3: [(0, 0), (1, 0), (0, 1), (3, 1)],
    4: [(0, 0, 0), (1, 0, 0), (0, 0, 1), (6, 4, 1), (3, 1, 0)],
    5: [(0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 0, 1), (10, 10, 5, 1)],
}
p2_detail, p2_ok = {}, True
for N, fps in rep.items():
    for fp in fps:
        r = solve_fingerprint(fp, N)
        key = 'N%d%s' % (N, fp)
        if r['status'] == 'ok':
            p2_detail[key] = '%s p2=%d' % (r['got'], r['parseval'])
            if r['got'] != fp or r['parseval'] != 4 ** N:
                p2_ok = False
        else:
            p2_detail[key] = r['status']
            p2_ok = False
results.append(('P2', '代表指纹 round-trip', p2_detail))
verdicts.append(('P2 round-trip 与 Parseval 全精确', p2_ok, sum(1 for v in p2_detail.values() if 'p2=' in v)))

# ---------- P3 N=4 全 70 指纹严格判定 ----------
n4_all = [(a, b, c) for a in range(7) for b in range(5) for c in range(2)]
p3_stat = {}
t0 = time.time()
for fp in n4_all:
    r = solve_fingerprint(fp, 4)
    p3_stat[fp] = r['status']
p3_feasible = sum(1 for v in p3_stat.values() if v == 'ok')
p3_infeasible = sum(1 for v in p3_stat.values() if v == 'infeasible')
p3_timeout = sum(1 for v in p3_stat.values() if v == 'timeout')
p3_target = p3_stat.get((3, 1, 0), 'missing')
p3_infeasible_list = [fp for fp, st in p3_stat.items() if st == 'infeasible']
results.append(('P3', 'N=4 全 70 指纹 可行/不可行/超时',
                (p3_feasible, p3_infeasible, p3_timeout, round(time.time() - t0, 1))))
results.append(('P3t', '1988 未命中案例 (3,1,0) 精确判定', p3_target))
results.append(('P3i', 'N=4 不可实现指纹清单（部分）', p3_infeasible_list[:12]))
verdicts.append(('P3 全 70 判定完成无超时', p3_timeout == 0 and p3_feasible + p3_infeasible == 70,
                 (p3_feasible, p3_infeasible, p3_timeout)))
verdicts.append(('P3t (3,1,0) 精确可行——1988 未命中系构造法局限', p3_target == 'ok', p3_target))

# ---------- P4 N=5 代表指纹 ----------
p4_detail = {}
t0 = time.time()
for fp in rep[5]:
    r = solve_fingerprint(fp, 5)
    p4_detail[fp] = (r['status'], round(r['seconds'], 3))
results.append(('P4', 'N=5 代表指纹判定与耗时', (p4_detail, round(time.time() - t0, 1))))
verdicts.append(('P4 N=5 代表指纹全部判定', all(v[0] != 'timeout' for v in p4_detail.values()),
                 sum(1 for v in p4_detail.values() if v[0] == 'ok')))

# ---------- P5 协议稳定性：两种 big-M ----------
p5_fp = [(0, 0), (1, 0), (0, 1), (3, 1)]
p5_detail = {}
for fp in p5_fp:
    a = solve_fingerprint(fp, 3, M_factor=2)
    b = solve_fingerprint(fp, 3, M_factor=4)
    p5_detail[fp] = (a['status'], b['status'])
p5_ok = all(x == y for x, y in p5_detail.values())
results.append(('P5', '两种 big-M 判定一致性', p5_detail))
verdicts.append(('P5 big-M 协议稳定', p5_ok, p5_detail))

# ---------- P6 独立交叉验证：N=4 全穷举（65536 个布尔函数） ----------
# MILP 给出 N=4 有 16 种不可实现指纹，与 1988 号「指纹层全部可实现」冲突。
# N=4 只有 2^16 个布尔函数，全穷举是决定性独立判据（不依赖 MILP formulation）。
X4e = chi_matrix(4)
subs4 = subsets_of(4)
D4 = 16
exhaustive = set()
for bits4 in range(2 ** D4):
    f4 = np.array([1.0 if (bits4 >> i) & 1 else -1.0 for i in range(D4)])
    m4 = (X4e.T @ f4).astype(int)
    fp4 = tuple(sum(1 for j, S in enumerate(subs4) if len(S) == k and m4[j] != 0)
                for k in range(2, 5))
    exhaustive.add(fp4)
all4_set = set(n4_all)
exh_imp = all4_set - exhaustive
milp_imp_set = {fp for fp, st in p3_stat.items() if st == 'infeasible'}
p6_ok = (len(exhaustive) == p3_feasible and exh_imp == milp_imp_set)
results.append(('P6', 'N=4 穷举 65536 函数 可实现/不可实现数', (len(exhaustive), len(exh_imp))))
results.append(('P6i', '穷举与 MILP 不可实现清单一致', p6_ok))
verdicts.append(('P6 穷举独立确认 MILP 判定（非 formulation 伪影）', p6_ok,
                 (len(exhaustive), len(exh_imp), len(milp_imp_set))))

# ---------- 报告 ----------
print('=' * 74)
print('第 1989 号：大 N 指纹反演的精确整数规划——可实现性严格判定')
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
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

ax = axes[0]
# n3=0/1 两行并排，横轴 n2，颜色显可行/不可行；不同 n4 用方块内数字标注
for row, n3 in enumerate([0, 1]):
    for a in range(7):
        st = p3_stat.get((a, n3, 0), '?')
        col = '#2e7d32' if st == 'ok' else ('#c62828' if st == 'infeasible' else '#9e9e9e')
        ax.add_patch(plt.Rectangle((a - 0.45, row - 0.45 + 0.5), 0.9, 0.9,
                                   facecolor=col, alpha=0.85, edgecolor='white'))
        ax.text(a, row + 0.5, 'n4=0', ha='center', va='center', fontsize=6, color='white')
        st1 = p3_stat.get((a, n3, 1), '?')
        col1 = '#2e7d32' if st1 == 'ok' else ('#c62828' if st1 == 'infeasible' else '#9e9e9e')
        ax.add_patch(plt.Rectangle((a - 0.45, row - 0.95 + 0.5), 0.9, 0.9,
                                   facecolor=col1, alpha=0.5, edgecolor='white'))
        ax.text(a, row - 0.5, 'n4=1', ha='center', va='center', fontsize=6)
ax.set_xlim(-0.6, 6.6); ax.set_ylim(-1.1, 2.2)
ax.set_xticks(range(7)); ax.set_yticks([0.5, -0.5]); ax.set_yticklabels(['n3=0', 'n3=1'])
ax.set_xlabel('n2（两体非零对数）'); ax.set_title('N=4 全 70 指纹可实现性（绿=可行）')
ax.grid(alpha=0.2)

ax = axes[1]
timings = []
for fp in [(0, 0), (1, 0), (0, 1), (3, 1)]:
    r = solve_fingerprint(fp, 3)
    timings.append(('N3', r['seconds']))
for fp in [(0, 0, 0), (6, 4, 1), (3, 1, 0)]:
    r = solve_fingerprint(fp, 4)
    timings.append(('N4', r['seconds']))
for fp in [(0, 0, 0, 0), (10, 10, 5, 1)]:
    r = solve_fingerprint(fp, 5)
    timings.append(('N5', r['seconds']))
lbl = [x[0] for x in timings]
val = [x[1] for x in timings]
ax.bar(range(len(lbl)), val, color='#1a5fb4')
ax.set_xticks(range(len(lbl))); ax.set_xticklabels(lbl)
ax.set_ylabel('求解时间（秒）'); ax.set_title('MILP 求解耗时随 N 标度')
ax.grid(alpha=0.3, axis='y')

fig.suptitle('第 1989 号：精确整数规划反演——可实现性严格判定', fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.93])
import os
os.makedirs('images', exist_ok=True)
fig.savefig('images/p1989_exact_milp.png', dpi=130)
print('figure saved: images/p1989_exact_milp.png')
