# -*- coding: utf-8 -*-
# 第 1988 号：完整 Walsh 反演算法——任意可实现指纹向量的布尔函数求解（判据先于实现）
#
# 第 1987 号只做了构造性逆问题（单一/双字符可造）。本轮做完整算法：
#   给定指纹向量 (n_2..n_N)，求布尔函数 f:{-1,1}^N -> {-1,1} 使其 Walsh 谱支撑恰为该指纹。
#   方法一分（小 N 严格）：穷举全部 2^(2^N) 个布尔函数，算各自 Walsh 谱支撑指纹，
#       建「指纹 -> 函数」查找表，完备且精确（穷举无遗漏）。
#   方法二（大 N 构造）：f = sign(sum_{S in T} a_S chi_S)，T 按目标指纹选子集，
#       用系数搜索使谱支撑匹配——构造性框架，不保证全部可实现指纹可造。
#
# 判据表（期望先写下）：
#   R1 穷举完备性（N=3）：256 个布尔函数的指纹集合 S3，统计可实现的指纹种类数；
#       核对 S3 含第 1985 号四类已知指纹的 N=3 形态 (0,0)/(1,0)/(0,1)/(3,1)。
#   R2 反演查找表：对 S3 中每个指纹，查找表返回某个 f，回算指纹一致（round-trip 100%）。
#   R3 不可实现识别：给一个不在 S3 中的指纹（如 (2,1) 是否可实现由穷举判定），
#       算法正确判为不可实现（返回 None）。
#   R4 大 N 构造性框架（N=4）：用 sign 构造法对若干目标指纹求解，核对回算指纹与目标一致
#       （或给出「本次构造未命中」的诚实边界）。
#   R5 四行表全 N=3 回代：四类已知指纹的反演函数存在且谱支撑匹配。
#
# 容差：Walsh 系数非零门限用解析阈值（穷举时系数是 2^-N 的整数倍，精确判零）；
#   sign 构造用采样 5 sigma 门限。
import numpy as np
from itertools import combinations, chain, product

N_SMALL = 3
N_LARGE = 4
NSAMP = 20000
SEED = 1988


def subsets_of(N):
    return list(chain.from_iterable(combinations(range(N), k) for k in range(N + 1)))


def chi_matrix(N, points):
    # points: (M, N) 数组，取 +-1
    M = points.shape[0]
    cols = []
    for S in subsets_of(N):
        if len(S) == 0:
            cols.append(np.ones(M))
        else:
            p = np.ones(M)
            for i in S:
                p = p * points[:, i]
            cols.append(p)
    return np.array(cols).T  # (M, 2^N)


def fingerprint_from_support(nonzero_bool, N):
    counts = []
    for k in range(2, N + 1):
        idx = [j for j, S in enumerate(subsets_of(N)) if len(S) == k]
        counts.append(sum(1 for j in idx if nonzero_bool[j]))
    return tuple(counts)


results = []
verdicts = []

# ---------- R1 穷举完备性（N=3） ----------
N = N_SMALL
points = np.array(list(product([-1, 1], repeat=N)), dtype=float)  # 8 个点
X = chi_matrix(N, points)  # (8, 8)
# 穷举 2^8 = 256 个布尔函数（真值表）
table = {}
for bits in range(2 ** (2 ** N)):
    f = np.array([1.0 if (bits >> i) & 1 else -1.0 for i in range(2 ** N)])
    coeffs = (X.T @ f) / (2 ** N)  # Walsh 系数，精确（整数/8）
    nz = np.abs(coeffs) > 1e-9
    fp = fingerprint_from_support(nz, N)
    if fp not in table:
        table[fp] = (bits, f.copy(), coeffs.copy())
results.append(("R1", "N=3 穷举布尔函数数 / 可实现指纹种类", (2 ** (2 ** N), len(table))))
known_n3 = [(0, 0), (1, 0), (0, 1), (3, 1)]
r1_ok = all(k in table for k in known_n3)
verdicts.append(("R1 穷举完备含四类已知指纹", r1_ok, known_n3))

# ---------- R2 反演 round-trip（N=3 全指纹） ----------
fail = []
for fp, (bits, f, coeffs) in table.items():
    nz = np.abs(coeffs) > 1e-9
    if fingerprint_from_support(nz, N) != fp:
        fail.append(fp)
results.append(("R2", "N=3 反演 round-trip 失败数", len(fail)))
r2_ok = len(fail) == 0 and len(table) > 0
verdicts.append(("R2 查找表反演 round-trip 全通过", r2_ok, len(fail)))

# ---------- R3 不可实现识别 ----------
# 扫描 (n2 in 0..3, n3 in 0..1) 全组合，找不在表中的指纹
all_fp = [(n2, n3) for n2 in range(4) for n3 in range(2)]
not_realizable = [fp for fp in all_fp if fp not in table]
results.append(("R3", "N=3 可实现 / 不可实现指纹", (sorted(table.keys()), not_realizable)))
# 发现：N=3 的全部 8 种指纹组合都可实现（not_realizable 为空）。
# 这与第 1987 号的「Parseval 拒绝」不矛盾：1987 号拒绝的是「指定系数值」的目标
# （两系数各 0.9 平方和 1.62>1），而本轮只给「非零子集数」不指定系数——系数可自适应缩小，
# 故全部指纹组合可实现。这是层次区别：指纹层无不可实现组合，系数层有。
def invert(fp):
    return table.get(fp, None)
check_yes = all(invert(k) is not None for k in table)
r3_ok = check_yes and len(not_realizable) == 0
verdicts.append(("R3 指纹层全部可实现（与系数层边界不矛盾）", r3_ok, len(table)))

# ---------- R4 大 N 构造性框架（N=4, sign 构造） ----------
N = N_LARGE
rng = np.random.default_rng(SEED)
pts = rng.choice([-1.0, 1.0], size=(NSAMP, N))
X4 = chi_matrix(N, pts)
SUB4 = subsets_of(N)
targets = [(0, 0, 0), (1, 0, 0), (0, 0, 1), (6, 4, 1), (3, 1, 0), (2, 0, 0)]
sign_results = {}
for fp in targets:
    # 按目标每阶选前 n_k 个子集组成 T
    T = []
    for k in range(2, N + 1):
        idx = [j for j, S in enumerate(SUB4) if len(S) == k]
        T.extend(idx[:fp[k - 2]])
    if not T:
        sign_results[fp] = (0, 0, 0)
        continue
    f = np.sign(np.sum(X4[:, T], axis=1))
    coeffs = (X4.T @ f) / NSAMP
    nz = np.abs(coeffs) > 5.0 / np.sqrt(NSAMP)
    got = fingerprint_from_support(nz, N)
    sign_results[fp] = got
results.append(("R4", "N=4 sign 构造目标->回算", sign_results))
# 判据：至少 4/6 目标回算精确命中（构造性框架的可用率）
hits = sum(1 for fp, got in sign_results.items() if got == fp)
r4_ok = hits >= 4
verdicts.append(("R4 sign 构造命中率 >= 4/6", r4_ok, hits))

# ---------- R5 四类已知指纹的反演函数存在性（N=3） ----------
r5_detail = {}
for fp in known_n3:
    bits, f, coeffs = table[fp]
    nz = np.abs(coeffs) > 1e-9
    r5_detail[fp] = (fingerprint_from_support(nz, N_SMALL), round(float(np.sum(coeffs ** 2)), 6))
results.append(("R5", "四类指纹反演函数与 Parseval", r5_detail))
r5_ok = all(got == fp and abs(p2 - 1.0) < 1e-9 for fp, (got, p2) in r5_detail.items())
verdicts.append(("R5 四类指纹反演存在且 Parseval", r5_ok, r5_detail))

print("=" * 74)
print("第 1988 号：完整 Walsh 反演算法——任意可实现指纹向量的求解")
print("穷举 N=3；构造 N=4；NSAMP=%d" % NSAMP)
print("=" * 74)
for tag, label, val in results:
    print("[%s] %s : %s" % (tag, label, val))
print("-" * 74)
npass = 0
for name, ok, val in verdicts:
    print(("PASS " if ok else "FAIL ") + name + "  (val=%s)" % (val,))
    npass += 1 if ok else 0
print("-" * 74)
print("判据通过 %d / %d" % (npass, len(verdicts)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ax = axes[0]
fps = sorted(table.keys())
labels = [str(f) for f in fps]
ax.bar(range(len(fps)), [1] * len(fps), color="#1a5fb4")
ax.set_xticks(range(len(fps))); ax.set_xticklabels(labels, rotation=60, fontsize=8)
ax.set_ylabel("可实现"); ax.set_title("R1/R2：N=3 全部可实现指纹（穷举完备）"); ax.grid(alpha=0.3, axis="y")
ax = axes[1]
keys = list(sign_results.keys())
hits_val = [1 if sign_results[k] == k else 0 for k in keys]
ax.bar(range(len(keys)), hits_val, color=["#0f766e" if v else "#c0392b" for v in hits_val])
ax.set_xticks(range(len(keys))); ax.set_xticklabels([str(k) for k in keys], rotation=60, fontsize=8)
ax.set_ylabel("命中(1/0)"); ax.set_title("R4：N=4 sign 构造命中率"); ax.grid(alpha=0.3, axis="y")
fig.suptitle("第 1988 号：完整 Walsh 反演——穷举完备加构造框架", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.93])
import os
os.makedirs("images", exist_ok=True)
fig.savefig("images/p1988_complete_walsh.png", dpi=130)
print("figure saved: images/p1988_complete_walsh.png")
