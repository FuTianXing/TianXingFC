# -*- coding: utf-8 -*-
"""
第 1609 号：P1 的一般图——块 Hessian 与代数连通度软模

背景
----
第 1494 号（标量三维周期格）与第 1553 号（三维块版）都把 Hessian 落成
图 Laplacian 或块 Laplacian，但只做周期立方格。P11 §3 把「一般图」列为
P1 的剩余补强项。本轮把它做掉：任意连通图上的锁定点 Hessian 与软模。

理论期望（判据之前先立）
------------------------
其一，能量 E = sum_(i,j) J[1-cos(theta_i-theta_j)] 在 theta=0 的 Hessian
是 J L_G（L_G 为图 Laplacian：对角为度、邻为 -1），与图的拓扑无关。

其二，零模数 = 图的连通分量数（Laplacian 的零度定理）。连通图给 1，
断开成 c 个分量给 c。

其三，最软非零模 = J lambda_2(L_G)，lambda_2 是代数连通度（Fiedler 值）。
四种标准图的解析值：路径 P_n 给 2-2cos(pi/n)、环 C_n 给 2-2cos(2pi/n)、
完全图 K_n 给 n、星图 S_n 给 1。

其四，块版谱相加在一般图上保持：lambda = J_in lambda^in_a + J_out lambda^L_k，
软模是 min(J_out lambda_2, M J_in)——完全图的站间耦合足够强时，软模会
从站间支转到站内支，这是一个只在一般图上才出现的判别。

判据
----
U1 Hessian 核对：五种连通图（P12、C12、K12、S12、随机 G(12,p)）的
   有限差分 Hessian 与 J L_G 的 Frobenius 相对差 < 1e-7（eps 三档扫描）。
U2 零模计数：五种连通图各给 1；两个 C6 的断开图给 2。
U3 软模对代数连通度：四种标准图的 lambda_min 与 J lambda_2 的相对差 < 1e-10，
   lambda_2 与解析值对照。
U4 块版软模切换（报告加判据）：M=3、J_in=1、J_out=0.5 下，
   软模 = min(J_out lambda_2, M J_in)，五种图逐一对照。

运行：python 验证脚本/p1609_general_graph.py（确定性，< 10 秒）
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

IMG = r"D:\software\TianXingFC\images\p1609_general_graph.png"
OUT = r"D:\software\TianXingFC\_tools\_p1609_results.json"

T0 = time.time()
N = 12
J = 1.0
JIN = 1.0
JOUT = 0.5
M = 3


def path_graph(n):
    return [(i, i + 1) for i in range(n - 1)]


def cycle_graph(n):
    return [(i, (i + 1) % n) for i in range(n)]


def complete_graph(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def star_graph(n):
    return [(0, i) for i in range(1, n)]


def random_connected(n, p=0.35, seed=7):
    rng = np.random.default_rng(seed)
    while True:
        edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p]
        # 连通性检查
        adj = {i: set() for i in range(n)}
        for i, j in edges:
            adj[i].add(j)
            adj[j].add(i)
        seen = {0}
        stack = [0]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        if len(seen) == n:
            return edges


def laplacian(n, edges):
    L = np.zeros((n, n))
    for i, j in edges:
        L[i, i] += 1.0
        L[j, j] += 1.0
        L[i, j] -= 1.0
        L[j, i] -= 1.0
    return L


def energy(th, edges, j=J):
    e = 0.0
    for i, k in edges:
        e += j * (1.0 - math.cos(th[i] - th[k]))
    return e


def num_hessian(n, edges, eps=1e-4, j=J):
    H = np.zeros((n, n))
    base = np.zeros(n)
    e0 = energy(base, edges, j)
    for i in range(n):
        base[i] += eps
        vp = energy(base, edges, j)
        base[i] -= 2 * eps
        vm = energy(base, edges, j)
        base[i] += eps
        H[i, i] = (vp - 2.0 * e0 + vm) / (eps * eps)
        for k in range(i + 1, n):
            base[i] += eps
            base[k] += eps
            vpp = energy(base, edges, j)
            base[k] -= 2 * eps
            vpm = energy(base, edges, j)
            base[i] -= 2 * eps
            vmm = energy(base, edges, j)
            base[k] += 2 * eps
            vmp = energy(base, edges, j)
            base[i] += eps
            base[k] -= eps
            H[i, k] = H[k, i] = (vpp - vpm - vmp + vmm) / (4 * eps * eps)
    return H


def n_zero(w, thr=1e-10):
    return int(np.sum(np.abs(w) < thr))


def block_hessian(n, edges, jin=JIN, jout=JOUT, m=M):
    Lin = np.full((m, m), -1.0)
    np.fill_diagonal(Lin, m - 1.0)
    return jin * np.kron(np.eye(n), Lin) + jout * np.kron(laplacian(n, edges), np.eye(m))


GRAPHS = {
    "P12路径": (N, path_graph(N)),
    "C12环": (N, cycle_graph(N)),
    "K12完全": (N, complete_graph(N)),
    "S12星": (N, star_graph(N)),
    "G(12,p)随机": (N, random_connected(N)),
}
LAM2_EXACT = {
    "P12路径": 2.0 - 2.0 * math.cos(math.pi / N),
    "C12环": 2.0 - 2.0 * math.cos(2.0 * math.pi / N),
    "K12完全": float(N),
    "S12星": 1.0,
}

print("=" * 78)
print("第 1609 号：P1 的一般图（块 Hessian 与代数连通度软模）")
print("=" * 78)

# ---------------- U1 ----------------
print()
print("[U1] 五种连通图的有限差分 Hessian 对 J L_G（eps 三档）")
res1 = {}
for name, (n, edges) in GRAPHS.items():
    Lg = laplacian(n, edges)
    best = float("inf")
    for eps in (1e-5, 1e-4, 1e-3):
        Hn = num_hessian(n, edges, eps)
        rel = float(np.linalg.norm(Hn - J * Lg) / np.linalg.norm(J * Lg))
        best = min(best, rel)
    res1[name] = best
    print("    %-12s 边数 %2d  最优相对差 %.2e" % (name, len(edges), best))
U1 = all(v < 1e-7 for v in res1.values())
print("    U1 %s（判据 < 1e-7）" % ("PASS" if U1 else "FAIL"))

# ---------------- U2 ----------------
print()
print("[U2] 零模计数")
res2 = {}
for name, (n, edges) in GRAPHS.items():
    w = np.linalg.eigvalsh(laplacian(n, edges))
    res2[name] = n_zero(w)
print("    五种连通图零模：%s" % res2)
# 断开：两个 C6
disc = cycle_graph(6) + [(i + 6, (j + 6)) for i, j in cycle_graph(6)]
nz_disc = n_zero(np.linalg.eigvalsh(laplacian(12, disc)))
print("    断开图（两个 C6）零模 %d（判据 2）" % nz_disc)
U2 = all(v == 1 for v in res2.values()) and nz_disc == 2
print("    U2 %s" % ("PASS" if U2 else "FAIL"))

# ---------------- U3 ----------------
print()
print("[U3] 软模 = J * 代数连通度")
res3 = {}
ok3 = True
for name in ("P12路径", "C12环", "K12完全", "S12星"):
    n, edges = GRAPHS[name]
    w = np.sort(np.linalg.eigvalsh(laplacian(n, edges)))
    lam2 = float(w[1])
    pred = LAM2_EXACT[name]
    rel2 = abs(lam2 / pred - 1.0)
    res3[name] = {"lam2": lam2, "pred": pred, "rel": rel2}
    print("    %-10s lambda_2=%.6f 解析=%.6f 相对差=%.2e" % (name, lam2, pred, rel2))
    ok3 = ok3 and rel2 < 1e-10
U3 = ok3
print("    U3 %s" % ("PASS" if U3 else "FAIL"))

# ---------------- U4 ----------------
print()
print("[U4] 块版软模（M=%d, J_in=%.1f, J_out=%.1f）：min(J_out lambda_2, M J_in)"
      % (M, JIN, JOUT))
res4 = {}
ok4 = True
for name, (n, edges) in GRAPHS.items():
    w = np.sort(np.linalg.eigvalsh(laplacian(n, edges)))
    lam2 = float(w[1])
    wb = np.sort(np.linalg.eigvalsh(block_hessian(n, edges)))
    soft = float(wb[n_zero(wb)])
    pred = min(JOUT * lam2, M * JIN)
    rel = abs(soft / pred - 1.0)
    branch = "站间" if JOUT * lam2 < M * JIN else "站内"
    res4[name] = {"soft": soft, "pred": pred, "rel": rel, "branch": branch}
    print("    %-12s 软模=%.4f 预言=%.4f（%s支）相对差=%.2e"
          % (name, soft, pred, branch, rel))
    ok4 = ok4 and rel < 1e-10
U4 = ok4
print("    U4 %s" % ("PASS" if U4 else "FAIL"))

RESULTS = {"U1": {"res": res1, "pass": U1},
           "U2": {"res": res2, "disc": nz_disc, "pass": U2},
           "U3": {"rows": res3, "pass": U3},
           "U4": {"rows": res4, "pass": U4}}

# ---------------- 图 ----------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
names = list(GRAPHS.keys())
l2 = [float(np.sort(np.linalg.eigvalsh(laplacian(*GRAPHS[k])))[1]) for k in names]
ax.bar(names, l2, color="#268")
ax.set_ylabel("$\\lambda_2$（代数连通度）")
ax.set_title("五种图的软模来源（U3）")
for tick in ax.get_xticklabels():
    tick.set_rotation(20)
ax.grid(alpha=.3, axis="y")

ax = axs[1]
ax.bar(names, [res4[k]["soft"] for k in names], color="#c33")
ax.set_ylabel("软模本征值")
ax.set_title("块版软模：站间/站内切换（U4）")
for tick in ax.get_xticklabels():
    tick.set_rotation(20)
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
print("汇总：U1 %s | U2 %s（%d vs 2）| U3 %s | U4 %s"
      % ("PASS" if U1 else "FAIL", "PASS" if U2 else "FAIL", nz_disc,
         "PASS" if U3 else "FAIL", "PASS" if U4 else "FAIL"))
print("用时 %.1f 秒" % (time.time() - T0))
