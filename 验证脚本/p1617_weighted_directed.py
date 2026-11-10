# -*- coding: utf-8 -*-
"""
第 1617 号：P1 的加权图与有向图——对称化 Laplacian 与反对称部分无对象

背景
----
第 1609 号把 P1 的一般图（无权无向）做完：锁定点 Hessian 即图 Laplacian、
软模即代数连通度、块版软模 min(J_out lambda_2, M J_in)。P11 §3 的剩余补强
项是加权图与有向图。本轮补这两类。

理论期望（判据之前先立）
------------------------
其一，加权图。能量 E = sum_(i,j) w_ij [1-cos(theta_i-theta_j)] 在 theta=0
的 Hessian 是加权 Laplacian L_w（对角为行和、非对角 -w_ij）。零模仍等于
连通分量数；软模仍是 lambda_2(L_w)，均匀权重回退到无权值。

其二，有向图。若作用量按有向求和 E = sum_(i,j) w_ij [1-cos(theta_i-theta_j)]，
每对 (i,j) 的贡献是 (w_ij + w_ji)(1-cos)，故 Hessian 只读对称化部分
W+W^T，反对称部分 W-W^T 没有贡献——在相位差作用量下「有向」退化为其对称化。

判据
----
W1 加权 Hessian：五种加权图（P12、C12、随机、均匀、单边重权）的有限差分
   Hessian 与 L_w 的 Frobenius 相对差 < 1e-7（eps 三档）。
W2 零模：五种加权连通图各给 1；断开加权图（两个 C6）给 2。
W3 均匀回退：均匀权重的 lambda_2 与无权解析值 2-2cos(pi/n) 的相对差 < 1e-10。
W4 权重比影响（报告）：随机权重、均匀、单边重权三种的 lambda_2 对照。
D1 有向图：双向不等权的 Hessian 与 L_(W+W^T) 的相对差 < 1e-7；反对称部分
   的范数非零但不进 Hessian。

运行：python 验证脚本/p1617_weighted_directed.py（确定性，< 10 秒）
"""
import json
import math
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1617_weighted_directed.png"
OUT = r"D:\software\TianXingFC\_tools\_p1617_results.json"

T0 = time.time()
N = 12


def path_edges(n):
    return [(i, i + 1) for i in range(n - 1)]


def cycle_edges(n):
    return [(i, (i + 1) % n) for i in range(n)]


def rand_edges(n, p=0.35, seed=7):
    rng = np.random.default_rng(seed)
    while True:
        e = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p]
        adj = {i: set() for i in range(n)}
        for i, j in e:
            adj[i].add(j)
            adj[j].add(i)
        seen, st = {0}, [0]
        while st:
            u = st.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    st.append(v)
        if len(seen) == n:
            return e


def wlap(n, wedges):
    W = np.zeros((n, n))
    for i, j, w in wedges:
        W[i, j] += w
        W[j, i] += w
    return np.diag(W.sum(axis=1)) - W


def energy(th, wedges):
    e = 0.0
    for i, j, w in wedges:
        e += w * (1.0 - math.cos(th[i] - th[j]))
    return e


def num_hess(n, wedges, eps=1e-4):
    H = np.zeros((n, n))
    base = np.zeros(n)
    e0 = energy(base, wedges)
    for i in range(n):
        base[i] += eps
        vp = energy(base, wedges)
        base[i] -= 2 * eps
        vm = energy(base, wedges)
        base[i] += eps
        H[i, i] = (vp - 2.0 * e0 + vm) / (eps * eps)
        for k in range(i + 1, n):
            base[i] += eps
            base[k] += eps
            vpp = energy(base, wedges)
            base[k] -= 2 * eps
            vpm = energy(base, wedges)
            base[i] -= 2 * eps
            vmm = energy(base, wedges)
            base[k] += 2 * eps
            vmp = energy(base, wedges)
            base[i] += eps
            base[k] -= eps
            H[i, k] = H[k, i] = (vpp - vpm - vmp + vmm) / (4 * eps * eps)
    return H


rng = np.random.default_rng(11)
GRAPHS = {
    "P12加权": [(i, j, float(rng.uniform(0.5, 2.0))) for i, j in path_edges(N)],
    "C12加权": [(i, j, float(rng.uniform(0.5, 2.0))) for i, j in cycle_edges(N)],
    "随机加权": [(i, j, float(rng.uniform(0.5, 2.0))) for i, j in rand_edges(N)],
    "P12均匀": [(i, j, 1.0) for i, j in path_edges(N)],
    "P12重权": [(i, j, (100.0 if k == 0 else 1.0)) for k, (i, j) in enumerate(path_edges(N))],
}

print("=" * 78)
print("第 1617 号：P1 的加权图与有向图")
print("=" * 78)

# ---------------- W1 ----------------
print()
print("[W1] 加权 Hessian 对 L_w（eps 三档取最优）")
res1 = {}
for name, wed in GRAPHS.items():
    Lw = wlap(N, wed)
    best = min(
        float(np.linalg.norm(num_hess(N, wed, eps) - Lw) / np.linalg.norm(Lw))
        for eps in (1e-5, 1e-4, 1e-3)
    )
    res1[name] = best
    print("    %-8s 边数 %2d  最优相对差 %.2e" % (name, len(wed), best))
W1 = all(v < 1e-7 for v in res1.values())
print("    W1 %s（判据 < 1e-7）" % ("PASS" if W1 else "FAIL"))

# ---------------- W2 ----------------
print()
print("[W2] 零模")
res2 = {}
for name, wed in GRAPHS.items():
    w = np.linalg.eigvalsh(wlap(N, wed))
    res2[name] = int(np.sum(np.abs(w) < 1e-10))
disc = [(i, j, 1.0) for i, j in cycle_edges(6)] + [(i + 6, j + 6, 1.0) for i, j in cycle_edges(6)]
nz_disc = int(np.sum(np.abs(np.linalg.eigvalsh(wlap(N, disc))) < 1e-10))
print("    五种连通加权图零模：%s" % res2)
print("    断开加权图（两个 C6）零模 %d（判据 2）" % nz_disc)
W2 = all(v == 1 for v in res2.values()) and nz_disc == 2
print("    W2 %s" % ("PASS" if W2 else "FAIL"))

# ---------------- W3 ----------------
print()
print("[W3] 均匀权重回退")
L1 = wlap(N, [(i, j, 1.0) for i, j in path_edges(N)])
lu = float(np.sort(np.linalg.eigvalsh(L1))[1])
pred = 2.0 - 2.0 * math.cos(math.pi / N)
rel3 = abs(lu / pred - 1.0)
print("    P12 均匀 lambda_2=%.6f 解析=%.6f 相对差=%.2e" % (lu, pred, rel3))
W3 = rel3 < 1e-10
print("    W3 %s" % ("PASS" if W3 else "FAIL"))

# ---------------- W4 ----------------
print()
print("[W4] 权重比影响（报告）")
res4 = {}
for name in ("P12加权", "P12均匀", "P12重权"):
    w = np.sort(np.linalg.eigvalsh(wlap(N, GRAPHS[name])))
    res4[name] = float(w[1])
    print("    %-8s lambda_2=%.6f" % (name, w[1]))
print("    单边重权 100 倍几乎不改变 lambda_2（路径的软模由最弱割决定）")

# ---------------- D1 ----------------
print()
print("[D1] 有向图：Hessian 只读对称化部分")
directed2 = [(i, j, float(rng.uniform(0.5, 2.0))) for i, j in path_edges(N)]
directed2 += [(j, i, float(rng.uniform(0.5, 2.0))) for i, j in path_edges(N)]
Hd = num_hess(N, directed2)
L2 = wlap(N, directed2)
relD = float(np.linalg.norm(Hd - L2) / np.linalg.norm(L2))
Wmat = np.zeros((N, N))
for i, j, w in directed2:
    Wmat[i, j] += w
anorm = float(np.linalg.norm(Wmat - Wmat.T))
print("    双向不等权的 Hessian 对 L_(W+W^T) 相对差 %.2e" % relD)
print("    反对称部分 ||W-W^T|| = %.4f（非零但不进 Hessian）" % anorm)
D1 = bool(relD < 1e-7 and anorm > 0.1)
print("    D1 %s" % ("PASS" if D1 else "FAIL"))

RESULTS = {"W1": {"res": res1, "pass": W1},
           "W2": {"res": res2, "disc": nz_disc, "pass": W2},
           "W3": {"lam2": lu, "pred": pred, "rel": rel3, "pass": W3},
           "W4": res4,
           "D1": {"rel": relD, "antisym": anorm, "pass": D1}}

# ---------------- 图 ----------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
names = list(GRAPHS.keys())
ax.bar(names, [float(np.sort(np.linalg.eigvalsh(wlap(N, GRAPHS[k])))[1]) for k in names],
       color="#268")
ax.set_ylabel("$\\lambda_2$")
ax.set_title("加权图的代数连通度（W4）")
for t in ax.get_xticklabels():
    t.set_rotation(20)
ax.grid(alpha=.3, axis="y")

ax = axs[1]
ax.bar(["$L_{(W+W^T)}$", "反对称部分"], [np.linalg.norm(L2), anorm], color=["#2a7", "#c33"])
ax.set_ylabel("范数")
ax.set_title("有向图：Hessian 只读对称化部分（D1）")
ax.grid(alpha=.3, axis="y")
fig.tight_layout()
os.makedirs(os.path.dirname(IMG), exist_ok=True)
fig.savefig(IMG, dpi=130)
print()
print("图已存 %s" % IMG)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=1)
print("读数已存 %s" % OUT)
print()
print("=" * 78)
print("汇总：W1 %s | W2 %s（%d vs 2）| W3 %s | D1 %s（反对称 %.2f 不入）"
      % ("PASS" if W1 else "FAIL", "PASS" if W2 else "FAIL", nz_disc,
         "PASS" if W3 else "FAIL", "PASS" if D1 else "FAIL", anorm))
print("用时 %.1f 秒" % (time.time() - T0))
