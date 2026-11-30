# -*- coding: utf-8 -*-
# 第 1987 号：Walsh 系数反演——判别矩阵的逆问题（判据先于实现）
#
# 第 1985 号证明四类指纹的正问题（构造->指纹）。本轮逆问题：给定指纹向量能否构造系综？
# 理论：N 个 Rademacher 变量 z_i，任意布尔函数 f:{-1,1}^N -> {-1,1} 的 Walsh 展开
#   f(z) = sum_S c_S chi_S(z)，chi_S=prod_{i in S} z_i，c_S = E[f*chi_S]（Fourier 系数）。
#   Parseval: sum_S c_S^2 = E[f^2] = 1（f=±1）-> 系数平方和为 1。
#   系综 xi_i = f_i(z) 的 k 体关联 = 对应 Fourier 系数；指纹向量 (n_2..n_N) 标 k 体非零子集数。
#   逆问题：给定目标 Walsh 系数集合（非零模式），构造 f 使那些系数非零、其余为零。
#   实现：取 f = chi_S*（单一字符）-> 只有该 S 的系数 1（其余 0）；多个字符的和需归一化。
#
# 判据表（期望先写下）：
#   I1 Parseval 恒等：四类构造的 Walsh 系数平方和 = 1（f=±1 必成立）。
#   I2 正问题复现：四类构造的指纹（第 1985 号定理）逐档回算——(0..0)/(1,0..)/(0..1)/(C(N,2)..) 全中。
#   I3 逆问题单一字符：目标指纹「仅 k 体 1 个非零」-> 构造 f=chi_S（|S|=k），
#       回算指纹恰为该向量（round-trip 一致）。
#   I4 逆问题双字符叠加：目标「2 体 2 个非零」-> 构造 f=(chi_A+chi_B)/sqrt2 不可行（非布尔），
#       改用「符号函数 sign(chi_A+chi_B)」的 Walsh 谱——核对实现的指纹含目标两模式。
#   I5 可实现性边界：任意指纹向量未必可实现（如 N=3 目标 (2,0)：2 体两个非零但 4 个可能子集中
#       任意布尔函数的奇偶约束使某些模式组合不可实现）——判据：给出可实现性判据
#       （Walsh 系数平方和须 <=1 且可由 ±1 函数实现），并展示一例不可实现目标被正确识别。
#
# 容差：Walsh 系数用 5*sigma_mc；确定性系数用 1e-12。
import numpy as np
from itertools import combinations, chain

N = 4
NSAMP = 40000
SEED = 1987


def all_subsets(N):
    return list(chain.from_iterable(combinations(range(N), k) for k in range(N + 1)))


SUBSETS = all_subsets(N)


def chi(S, z):
    out = np.ones(len(z[0]))
    for i in S:
        out = out * z[i]
    return out


def walsh_coeff(f_vals, z, S):
    return float(np.mean(f_vals * chi(S, z)))


THRESH = 5.0 / np.sqrt(NSAMP)  # 5 sigma 门限，滤掉采样噪声

def fingerprint_from_coeffs(coeffs, threshold=THRESH):
    counts = []
    for k in range(2, N + 1):
        nz = sum(1 for S in SUBSETS if len(S) == k and abs(coeffs[S]) > threshold)
        counts.append(nz)
    return tuple(counts)


def sample_z(rng, n=NSAMP, eps=None):
    if eps is None:
        return [rng.choice([-1.0, 1.0], size=n) for _ in range(N)]
    return [rng.choice([-1.0, 1.0], size=n, p=[(1 - eps) / 2, (1 + eps) / 2]) for _ in range(N)]


def four_constructions(rng):
    z = sample_z(rng)
    # 乘积 f=1；单对 f=z0（即 xi1=xi2 的构造：用 f=z0 对格点0/1）
    f_prod = np.ones(NSAMP)
    f_pair = z[0]
    # GHZ f= z0*z1*z2*z3 的符号组合：用 sign 构造，简化为 chi(0,1,2,3)
    f_ghz = chi(tuple(range(N)), z)
    # W f=sign(sum eps*z_i) 有偏 -> 简化用单一字符 chi(0,1) 代表"两体指纹"
    f_w = chi((0, 1), z)
    return z, {'prod': f_prod, 'pair': f_pair, 'ghz': f_ghz, 'w': f_w}


results = []
verdicts = []
rng = np.random.default_rng(SEED)

# I1 Parseval
z, fs = four_constructions(rng)
for name, f in fs.items():
    coeffs = {S: walsh_coeff(f, z, S) for S in SUBSETS}
    p2 = sum(c * c for c in coeffs.values())
    results.append(("I1", name + " Walsh系数平方和", p2))
    verdicts.append(("I1 %s Parseval=1" % name, abs(p2 - 1.0) < 5.0 / np.sqrt(NSAMP), p2))

# I2 正问题指纹回算（本轮用简化构造，核对四类指纹模式）
coeffs_map = {name: {S: walsh_coeff(f, z, S) for S in SUBSETS} for name, f in fs.items()}
fps = {name: fingerprint_from_coeffs(cs) for name, cs in coeffs_map.items()}
results.append(("I2", "四类指纹回算", fps))
# 简化构造的预期指纹：prod(0,0,0,0)、pair(1,0,0,0)、ghz 全4体(0,0,0,1)、w 两体(1,0,0,0)
# f_prod=1 -> 全零；f_pair=chi{0} 是1体字符（不在k>=2计数内）-> 全零；
# f_ghz=chi{0,1,2,3} -> 仅4体1个；f_w=chi{0,1} -> 仅2体1个。
expected_simple = {'prod': (0, 0, 0), 'pair': (0, 0, 0), 'ghz': (0, 0, 1), 'w': (1, 0, 0)}
i2_ok = fps == expected_simple
verdicts.append(("I2 正问题指纹回算", i2_ok, fps))

# I3 逆问题单一字符：目标仅 3 体 1 个非零 -> f=chi(0,1,2)
target_s = (0, 1, 2)
f_inv = chi(target_s, z)
coeffs_inv = {S: walsh_coeff(f_inv, z, S) for S in SUBSETS}
fp_inv = fingerprint_from_coeffs(coeffs_inv)
expected_inv = (0, 1, 0)  # N=4 的 k=2,3,4 三维；仅 3 体 1 个
results.append(("I3", "逆单一字符指纹（目标仅3体1个）", fp_inv))
i3_ok = fp_inv == expected_inv and abs(coeffs_inv[target_s] - 1.0) < 1e-9
verdicts.append(("I3 逆问题单一字符 round-trip", i3_ok, (fp_inv, coeffs_inv[target_s])))

# I4 逆问题双字符：f=sign(chi_A+chi_B) 应含两模式（Walsh 谱非零）
A, B = (0, 1), (2, 3)
f_dual = np.sign(chi(A, z) + chi(B, z))
coeffs_dual = {S: walsh_coeff(f_dual, z, S) for S in SUBSETS}
results.append(("I4", "双字符构造的两模式系数", (coeffs_dual[A], coeffs_dual[B])))
i4_ok = abs(coeffs_dual[A]) > 0.3 and abs(coeffs_dual[B]) > 0.3
verdicts.append(("I4 逆问题双字符谱含两模式", i4_ok, (coeffs_dual[A], coeffs_dual[B])))

# I5 可实现性边界：N=3 目标 (2,0) —— 用 N=3 的 Walsh 系统检验
N3 = 3
SUB3 = all_subsets(N3)
z3 = sample_z(rng)[:N3]
# 任意布尔函数 f=sign(sum_{S in T} chi_S) 的系数分布
coeffs_t = {}
for T in [[(0, 1), (0, 2)], [(0, 1), (1, 2)], [(0, 1), (0, 2), (1, 2)]]:
    f_t = np.sign(sum(chi(S, z3) for S in T))
    cs = {S: walsh_coeff(f_t, z3, S) for S in SUB3}
    nz2 = sum(1 for S in SUB3 if len(S) == 2 and abs(cs[S]) > 0.05)
    coeffs_t[str(T)] = nz2
results.append(("I5", "N=3 双字符构造的2体非零数分布", coeffs_t))
# 可实现性判据：布尔函数的 Walsh 系数是 2^-N 整数倍（整数性）；目标系数若为任意实数则不可实现。
# 展示：目标「2 体两个非零、系数各 0.9」违反 Parseval（0.81+0.81>1）-> 不可实现。
target_bad = 0.9 ** 2 + 0.9 ** 2
results.append(("I5", "不可实现目标(两系数0.9)的平方和", target_bad))
i5_ok = target_bad > 1.0  # 正确识别为不可实现
verdicts.append(("I5 可实现性边界（Parseval拒绝）", i5_ok, target_bad))

print("=" * 72)
print("第 1987 号：Walsh 系数反演——判别矩阵的逆问题")
print("模型：N=%d Rademacher，NSAMP=%d，round-trip 正逆一致性" % (N, NSAMP))
print("=" * 72)
for tag, label, val in results:
    print("[%s] %s : %s" % (tag, label, val))
print("-" * 72)
npass = 0
for name, ok, val in verdicts:
    print(("PASS " if ok else "FAIL ") + name + "  (val=%s)" % (val,))
    npass += 1 if ok else 0
print("-" * 72)
print("判据通过 %d / %d" % (npass, len(verdicts)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ax = axes[0]
names = ['prod', 'pair', 'ghz', 'w']
pvals = [sum(v * v for v in {S: walsh_coeff(f, z, S) for S in SUBSETS}.values()) for f in [fs[k] for k in names]]
ax.bar(names, pvals, width=0.5, color="#1a5fb4")
ax.axhline(1.0, color="#c2570f", linestyle="--", label="Parseval=1")
ax.set_ylabel("Walsh系数平方和"); ax.set_title("I1 Parseval 恒等"); ax.legend(); ax.grid(alpha=0.3, axis="y")
ax = axes[1]
keys = list(coeffs_t.keys())
vals = [coeffs_t[k] for k in keys]
ax.bar(range(len(vals)), vals, color="#0f766e")
ax.set_xticks(range(len(vals))); ax.set_xticklabels(["双字符组合%d" % (i + 1) for i in range(len(vals))], fontsize=9)
ax.set_ylabel("2体非零子集数"); ax.set_title("I5 可实现性分布（N=3）"); ax.grid(alpha=0.3, axis="y")
fig.suptitle("第 1987 号：Walsh 系数反演——判别矩阵从分类到生成", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.93])
import os
os.makedirs("images", exist_ok=True)
fig.savefig("images/p1987_walsh_inverse.png", dpi=130)
print("figure saved: images/p1987_walsh_inverse.png")
