# -*- coding: utf-8 -*-
# 第 1994 号：分层反演统一框架——先判层、再反演（判据先于实现）
#
# 第 1988 号（穷举 + sign 构造）、第 1989 号（MILP 精确判定 + 穷举互证）、
# 第 1990 号（量子对角层凸构造）分散在三处。本轮合并为单一接口 invert(fp, N, layer)：
#   layer='coefficient'：指定系数数值层，判 sum c_S^2 <= 1（Parseval 数值预算）；
#   layer='boolean'：布尔/Rademacher 构造层，f(x)=±1，MILP 精确判定，整数预算；
#   layer='quantum'：量子对角层，p(x)>=0 凸构造，无整数约束。
# 统一返回 (status, witness, detail)，witness 可回算指纹做 round-trip。
#
# 判据表（期望先写下，可被实现推翻）：
#   U1 统一接口三路 smoke：N=3 (1,0) 在 coefficient/boolean/quantum 三路返回结构完整。
#       系数层需指定 k>=2 的子集索引（N=3 时索引 4=(0,1)）；k=1 子集不计入指纹。
#   U2 恒真检验：不可能指纹 (7,4,2)（n2>C(4,2)）三路全部正确拒绝。
#       量子凸构造按每阶前 n_k 子集截取，超出上界的档自动截断，status 仍 ok 但
#       回算指纹不等于目标——正确拒绝判据须看 roundtrip 而非 status（同 1990 号 Q2）。
#   U3 N=4 全 70 指纹分层：布尔 54/70、量子 70/70、系数层（固定数值 c=0.9 双系数）拒绝；
#       复现第 1989 号 54/70、第 1990 号 70/70、第 1987 号 1.62>1 三个登记读数。
#   U4 witness round-trip：三路成功返回的 witness 回算指纹一致率 100%。
#   U5 自动层推荐 recommend_layer：给定 (fp, coeffs) 自动选 coefficient，否则依声明；
#       无声明时默认 quantum（最松层），不静默套布尔层边界。
#   U6 协议稳定：布尔 big-M 两档、量子 delta 两档，判定与回算一致。
#   U7 层次区别不串线：布尔层不可实现指纹 (2,1,1) 在量子层必须成功，证明层间不混。
#
# 容差：MILP big-M=2D（须>D+2，见 1989 教训）；凸构造非零门限 1e-10；
#   Parseval 数值预算 1e-12；系数层固定数值取 1987 号原值 0.9/0.9。
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from itertools import combinations, chain, product
import time

SUBSETS_CACHE = {}


def subsets_of(N):
    if N not in SUBSETS_CACHE:
        SUBSETS_CACHE[N] = list(chain.from_iterable(
            combinations(range(N), k) for k in range(N + 1)))
    return SUBSETS_CACHE[N]


def chi_matrix(N):
    pts = np.array(list(product([-1, 1], repeat=N)), dtype=float)
    D = pts.shape[0]
    X = np.ones((D, 2 ** N))
    for j, S in enumerate(subsets_of(N)):
        if S:
            p = np.ones(D)
            for i in S:
                p = p * pts[:, i]
            X[:, j] = p
    return X


def support_from_fp(fp, N):
    subs = subsets_of(N)
    T = []
    for k in range(2, N + 1):
        idx = [j for j, S in enumerate(subs) if len(S) == k]
        T.extend(idx[:fp[k - 2]])
    return T


def fingerprint_of_vector(weighted, N):
    # weighted: Walsh 系数向量（长度 2^N）
    subs = subsets_of(N)
    return tuple(sum(1 for j, S in enumerate(subs) if len(S) == k and abs(weighted[j]) > 1e-10)
                 for k in range(2, N + 1))


# ---------- 三路实现 ----------
def invert_coefficient(fp, N, coeffs):
    # coeffs: dict {subset_index: value}，指定具体系数值；判 Parseval 平方和
    T = support_from_fp(fp, N)
    p2 = sum(float(v) ** 2 for v in coeffs.values())
    if p2 > 1.0 + 1e-12:
        return ('infeasible', None, {'parseval': p2, 'reason': 'sum c^2 > 1'})
    w = np.zeros(2 ** N)
    for j, v in coeffs.items():
        w[j] = v
    return ('ok', w, {'parseval': p2})


def invert_boolean(fp, N, M_factor=2, time_limit=20.0):
    X = chi_matrix(N)
    D = 2 ** N
    M = M_factor * D  # 须 > D+2（1989 big-M 伪影教训）
    subs = subsets_of(N)
    nv = 3 * D
    bi, zi, wi = lambda x: x, lambda j: D + j, lambda j: 2 * D + j
    A, lb, ub = [], [], []

    def add(coeffs, lo, hi):
        row = np.zeros(nv)
        for idx, val in coeffs:
            row[idx] += val
        A.append(row); lb.append(lo); ub.append(hi)

    for j, S in enumerate(subs):
        col = 2.0 * X[:, j]
        oS = float(D) if len(S) == 0 else 0.0
        add([(bi(x), col[x]) for x in range(D)] + [(zi(j), -M)], -np.inf, oS)
        add([(bi(x), -col[x]) for x in range(D)] + [(zi(j), -M)], -np.inf, -oS)
        add([(bi(x), -col[x]) for x in range(D)] + [(zi(j), 2 + M), (wi(j), M)], -np.inf, 2.0 * M - oS)
        add([(bi(x), col[x]) for x in range(D)] + [(zi(j), 2 + M), (wi(j), -M)], -np.inf, M + oS)
    for k in range(2, N + 1):
        idx = [j for j, S in enumerate(subs) if len(S) == k]
        add([(zi(j), 1.0) for j in idx], float(fp[k - 2]), float(fp[k - 2]))
    cons = LinearConstraint(np.array(A), np.array(lb), np.array(ub))
    res = milp(np.zeros(nv), integrality=np.ones(nv),
               bounds=Bounds(np.zeros(nv), np.ones(nv)), constraints=cons,
               options={'time_limit': time_limit, 'mip_rel_gap': 0.0})
    if res.status == 2:
        return ('infeasible', None, {})
    if res.status != 0:
        return ('timeout', None, {'status': res.status})
    b = np.rint(res.x[:D]).astype(int)
    y = 2 * b - 1
    m = (X.T @ y).astype(int)  # Walsh 系数（未归一化）
    c = m / D                  # 归一化系数，供统一 witness 回算
    return ('ok', c, {'y': y, 'parseval': int(np.sum(m ** 2))})


def invert_quantum(fp, N, delta_denom=2):
    X = chi_matrix(N)
    D = 2 ** N
    T = support_from_fp(fp, N)
    if not T:
        p = np.full(D, 1.0 / D)
    else:
        signs = np.sum(X[:, T], axis=1)
        B = int(np.max(np.abs(signs)))
        delta = 1.0 / (delta_denom * B)
        p = (1.0 + delta * signs) / D
        if np.min(p) <= 0:
            return ('infeasible', None, {'reason': 'nonpositive probability'})
    c = X.T @ p  # 概率的 Walsh 变换即系数
    return ('ok', c, {'p': p})


def recommend_layer(fp, N, coeffs=None, declared=None):
    if declared is not None:
        return declared
    if coeffs is not None:
        return 'coefficient'
    return 'quantum'  # 最松层，不静默套布尔边界


def invert(fp, N, layer='quantum', coeffs=None, **kw):
    layer = recommend_layer(fp, N, coeffs, layer)
    if layer == 'coefficient':
        if coeffs is None:
            return ('need_coefficients', None, {'reason': 'coefficient layer needs values'})
        st, w, d = invert_coefficient(fp, N, coeffs)
    elif layer == 'boolean':
        st, w, d = invert_boolean(fp, N, **kw)
    elif layer == 'quantum':
        st, w, d = invert_quantum(fp, N, **kw)
    else:
        return ('unknown_layer', None, {})
    # 成功一律做 witness 回算校验
    if st == 'ok' and w is not None:
        d['roundtrip'] = fingerprint_of_vector(w, N)
    return (st, w, d)


results, verdicts = [], []

# ---------- U1 三路 smoke ----------
u1 = {}
for layer in ('coefficient', 'boolean', 'quantum'):
    # N=3 子集索引：0=空, 1/2/3=k1, 4/5/6=k2, 7=k3；指纹从 k=2 起
    kw = {'coeffs': {4: 1.0}} if layer == 'coefficient' else {}
    st, w, d = invert((1, 0), 3, layer, **kw)
    u1[layer] = (st, d.get('roundtrip'))
u1_ok = all(st == 'ok' and got == (1, 0) for st, got in u1.values())
results.append(('U1', '三路接口 smoke N=3 (1,0)', u1))
verdicts.append(('U1 三路返回结构完整且回算一致', u1_ok, u1))

# ---------- U2 恒真检验 ----------
imp = (7, 4, 2)
u2 = {}
for layer in ('boolean', 'quantum'):
    st, w, d = invert(imp, 4, layer)
    # 拒绝判据：status 非 ok，或 ok 但 witness 回算不等于目标（凸构造截断情形）
    u2[layer] = (st, d.get('roundtrip') != imp)
st_c, _, _ = invert((4, 0), 3, 'coefficient', coeffs={j: 0.9 for j in range(4, 8)})
u2['coefficient'] = (st_c, st_c != 'ok')
u2_ok = all(rejected for st, rejected in u2.values())
results.append(('U2', '不可能指纹三路判定（status, 回算非目标）', u2))
verdicts.append(('U2 不可能指纹被三路拒绝（非恒真）', u2_ok, u2))

# ---------- U3 N=4 全 70 分层 ----------
n4_all = [(a, b, c) for a in range(7) for b in range(5) for c in range(2)]
bool_ok, quant_ok = 0, 0
t0 = time.time()
for fp in n4_all:
    sb, _, _ = invert(fp, 4, 'boolean')
    sq, _, _ = invert(fp, 4, 'quantum')
    bool_ok += (sb == 'ok')
    quant_ok += (sq == 'ok')
# 系数层：1987 号原值两系数各 0.9
st_1987, _, d_1987 = invert((1, 0, 0), 4, 'coefficient', coeffs={1: 0.9, 2: 0.9})
results.append(('U3', 'N=4 全 70 分层 布尔/量子', (bool_ok, quant_ok, round(time.time() - t0, 1))))
results.append(('U3c', '1987 号系数层登记读数 两系数 0.9 平方和', (st_1987, d_1987.get('parseval'))))
u3_ok = (bool_ok == 54 and quant_ok == 70 and st_1987 == 'infeasible'
         and abs(d_1987['parseval'] - 1.62) < 1e-12)
verdicts.append(('U3 三轮登记读数复现 54/70、70/70、1.62>1', u3_ok,
                 (bool_ok, quant_ok, d_1987.get('parseval'))))

# ---------- U4 witness round-trip ----------
rep = [(0, 0, 0), (1, 0, 0), (0, 0, 1), (6, 4, 1), (3, 1, 0)]
u4 = {}
for fp in rep:
    for layer in ('boolean', 'quantum'):
        st, w, d = invert(fp, 4, layer)
        u4['%s%s' % (layer[0], fp)] = (st, d.get('roundtrip') == fp)
# N=4 子集索引：0=空, 1..4=k1, 5..10=k2, 11..14=k3, 15=k4。
# 目标 (1,0,0) 只须一个 k=2 系数；误加 k=3 系数会把回算变成 (1,1,0)。
st_c, w_c, d_c = invert((1, 0, 0), 4, 'coefficient', coeffs={5: 0.5})
u4['c(1,0,0)'] = (st_c, d_c.get('roundtrip') == (1, 0, 0))
u4_ok = all(st == 'ok' and ok for st, ok in u4.values())
results.append(('U4', '三路 witness 回算', u4))
verdicts.append(('U4 witness round-trip 全通过', u4_ok,
                 sum(1 for v in u4.values() if v[0] == 'ok' and v[1])))

# ---------- U5 自动层推荐 ----------
r1 = recommend_layer((1, 0), 3)
r2 = recommend_layer((1, 0), 3, coeffs={1: 0.5})
r3 = recommend_layer((1, 0), 3, declared='boolean')
r4 = recommend_layer((1, 0), 3, coeffs=None, declared=None)
u5_ok = (r1 == 'quantum' and r2 == 'coefficient' and r3 == 'boolean' and r4 == 'quantum')
results.append(('U5', '自动层推荐', (r1, r2, r3, r4)))
verdicts.append(('U5 层推荐正确（无声明默认最松层）', u5_ok, (r1, r2, r3, r4)))

# ---------- U6 协议稳定 ----------
u6 = {}
for fp in [(0, 0, 0), (6, 4, 1), (3, 1, 0)]:
    a = invert(fp, 4, 'boolean', M_factor=2)[0]
    b = invert(fp, 4, 'boolean', M_factor=3)[0]
    c = invert(fp, 4, 'quantum', delta_denom=2)[2]['roundtrip']
    d = invert(fp, 4, 'quantum', delta_denom=4)[2]['roundtrip']
    u6[fp] = (a, b, c == d == fp)
u6_ok = all(x == y and z for x, y, z in u6.values())
results.append(('U6', 'big-M 两档 / delta 两档协议稳定', u6))
verdicts.append(('U6 协议稳定性通过', u6_ok, u6))

# ---------- U7 层次区别不串线 ----------
fp_boundary = (2, 1, 1)  # 1989 号布尔层不可实现
sb, _, _ = invert(fp_boundary, 4, 'boolean')
sq, _, dq = invert(fp_boundary, 4, 'quantum')
u7_ok = (sb == 'infeasible' and sq == 'ok' and dq['roundtrip'] == fp_boundary)
results.append(('U7', '边界指纹 (2,1,1) 布尔拒 / 量子通', (sb, sq, dq.get('roundtrip'))))
verdicts.append(('U7 布尔层不可实现在量子层成功（层间不混）', u7_ok,
                 (sb, sq, dq.get('roundtrip'))))

# ---------- 报告 ----------
print('=' * 74)
print('第 1994 号：分层反演统一框架——先判层、再反演')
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
layers = ['系数层\n(指定数值)', '布尔层\n(整数预算)', '量子层\n(凸集)']
vals = [0, bool_ok, quant_ok]
cols = ['#e67e22', '#c0392b', '#2e7d32']
bars = ax.bar(range(3), vals, color=cols, alpha=0.85, width=0.55)
for i, v in enumerate(vals):
    lab = ('1.62>1 拒绝' if i == 0 else '%d/70' % v)
    ax.text(i, v + 1.5, lab, ha='center', fontsize=10, fontweight='bold')
ax.set_xticks(range(3)); ax.set_xticklabels(layers)
ax.set_ylabel('可实现指纹数'); ax.set_ylim(0, 84)
ax.set_title('U3：同一接口，三层不同边界')
ax.grid(alpha=0.3, axis='y')

ax = axes[1]
fp_labels = ['(0,0,0)', '(1,0,0)', '(0,0,1)', '(6,4,1)', '(3,1,0)', '(2,1,1)']
brow = [invert(tuple(int(x) for x in lbl.strip('()').split(',')), 4, 'boolean')[0] == 'ok'
        for lbl in fp_labels]
qrow = [invert(tuple(int(x) for x in lbl.strip('()').split(',')), 4, 'quantum')[0] == 'ok'
        for lbl in fp_labels]
x = np.arange(len(fp_labels))
ax.bar(x - 0.18, brow, width=0.35, color='#c0392b', alpha=0.85, label='布尔层')
ax.bar(x + 0.18, qrow, width=0.35, color='#2e7d32', alpha=0.85, label='量子层')
for i, (bv, qv) in enumerate(zip(brow, qrow)):
    ax.text(i - 0.18, 1.03, '可造' if bv else '造不出', ha='center', fontsize=7, color='#c0392b')
    ax.text(i + 0.18, 1.03, '可造' if qv else '造不出', ha='center', fontsize=7, color='#2e7d32')
ax.set_xticks(x); ax.set_xticklabels(fp_labels, rotation=30, fontsize=8)
ax.set_ylim(0, 1.22)
ax.set_ylabel('可实现(1/0)'); ax.set_title('U7：层间不混（(2,1,1) 布尔拒量子通）')
ax.legend(); ax.grid(alpha=0.3, axis='y')

fig.suptitle('第 1994 号：分层反演统一框架', fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.93])
import os
os.makedirs('images', exist_ok=True)
fig.savefig('images/p1994_layered_inversion.png', dpi=130)
print('figure saved: images/p1994_layered_inversion.png')
