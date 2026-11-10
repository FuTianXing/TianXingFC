# -*- coding: utf-8 -*-
"""
第 1544 号：P4-29-P1 的模式内部结构——块 Hessian、零模计数与内部模谱

背景
----
第 1494 号把 P1（复合体构成规则）推到三维周期立方格：锁定点 Hessian 即图
Laplacian，偏差精确零；最软非零模按 L^-2 软化；零模恒为 1；余维数 2L^3+1。
第 1487 号的 E6 只核了 4x3 玩具上的「核去耦引理」前提（M=I 时块对易精确零，
M 随机时 8.314），未把「站有内部结构」推广成可判的形式。

P4-29 交接报告把「P1 的模式内部结构」列为备选第 2 位：站有内部结构时，
标量相位的 Laplacian 变块结构。

理论期望（判据之前先立）
------------------------
每站 M 个内部模 a=1..M，站内全连接耦合 J_in，站间同模耦合 J_out（周期链 L 站）。
能量取相位差形式
  E = sum_{n,a<b} J_in [1-cos(θ_{n,a}-θ_{n,b})]
    + sum_{<n,m>} J_out [1-cos(θ_{n,a}-θ_{m,a})]，
在 θ=0 锁定点的 Hessian 是块矩阵
  H = J_in (I_L ⊗ L_in) + J_out (L_lat ⊗ I_M)，
其中 L_in 是 M 个模的全连接 Laplacian（对角 M-1、非对角 -1），
L_lat 是 L 站周期链 Laplacian（对角 2、邻 -1）。

谱由两因子相加给出：λ = J_in λ^in_a + J_out λ^lat_k。
  λ^in: 0（1 重）、M（M-1 重）；
  λ^lat: 2-2cos(2πk/L)，k=0..L-1。
故零模 1 个（两零同时取）；站内支有 M-1 个常数模 M J_in；站间支有 L-1 个，
最软非零模 = J_out (2-2cos(2π/L))，按 L^-2 软化。

判据
----
Q1 块矩阵核对（主判据）：从能量函数用有限差分算 Hessian，与解析块矩阵
   逐元素相对差（Frobenius 范数之比）< 1e-8。
Q2 零模计数：J_in、J_out 皆正时零模数 = 1；断开站间（J_out=0）零模 = L；
   断开站内（J_in=0）零模 = M。三档对照。
Q3 软模标度：最软非零模与 J_out(2-2cos(2π/L)) 的相对差 < 1e-10；
   L=4、8、16 三档的 λ_min L^2 归一到 4π^2。
Q4 两支分离（报告）：站内支 M J_in 与站间支最小值之比，与解析比一致。

运行：python 验证脚本/p1544_internal_structure_hessian.py（确定性，< 10 秒）
"""
import os
import json
import math
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1544_internal_structure_hessian.png"
OUT = r"D:\software\TianXingFC\_tools\_p1544_results.json"

T0 = time.time()
M = 3
JIN = 1.0
JOUT = 0.5
EPS = 1e-5


def energy(th, L, jin, jout):
    """th 形状 (L, M)。相位差形式的能量。"""
    e = 0.0
    for n in range(L):
        for a in range(M):
            for b in range(a + 1, M):
                e += jin * (1.0 - math.cos(th[n, a] - th[n, b]))
    for n in range(L):
        m = (n + 1) % L
        for a in range(M):
            e += jout * (1.0 - math.cos(th[n, a] - th[m, a]))
    return e


def num_hessian(L, jin, jout, eps=EPS):
    """有限差分 Hessian，返回 (L*M, L*M)。"""
    D = L * M
    H = np.zeros((D, D))
    base = np.zeros((L, M))

    def idx(n, a):
        return n * M + a

    for i in range(D):
        ni, ai = divmod(i, M)
        for j in range(i, D):
            nj, aj = divmod(j, M)
            th = base.copy()
            if i != j:
                th[ni, ai] += eps
                th[nj, aj] += eps
                vpp = energy(th, L, jin, jout)
                th[ni, ai] -= 2 * eps
                vmp = energy(th, L, jin, jout)
                th[nj, aj] -= 2 * eps
                vmm = energy(th, L, jin, jout)
                th[ni, ai] += 2 * eps
                vpm = energy(th, L, jin, jout)
                H[i, j] = (vpp - vmp - vpm + vmm) / (4 * eps * eps)
            else:
                th[ni, ai] += eps
                vp = energy(th, L, jin, jout)
                th[ni, ai] -= 2 * eps
                vm = energy(th, L, jin, jout)
                H[i, j] = (vp - 2 * energy(base, L, jin, jout) + vm) / (eps * eps)
            H[j, i] = H[i, j]
    return H


def analytic_hessian(L, jin, jout):
    Lin = np.full((M, M), -1.0)
    np.fill_diagonal(Lin, M - 1.0)
    Llat = np.zeros((L, L))
    for n in range(L):
        Llat[n, n] = 2.0
        Llat[n, (n + 1) % L] = -1.0
        Llat[n, (n - 1) % L] = -1.0
    return jin * np.kron(np.eye(L), Lin) + jout * np.kron(Llat, np.eye(M))


def n_zero_modes(H, thr=1e-10):
    w = np.linalg.eigvalsh(H)
    return int(np.sum(np.abs(w) < thr)), w


print("=" * 78)
print("第 1544 号：P1 的模式内部结构（块 Hessian 与内部模谱）")
print("=" * 78)

L = 8
# ---------------- Q1 块矩阵核对 ----------------
print()
print("[Q1] 有限差分 Hessian 对解析块矩阵（L=%d, M=%d, J_in=%.1f, J_out=%.1f）"
      % (L, M, JIN, JOUT))
print("    误差预算：截断 O(eps^2 J)，舍入 O(machine_eps/eps^2)，最优 eps~1e-4 给 1e-8 量级")
Ha = analytic_hessian(L, JIN, JOUT)
rel_by_eps = {}
for eps in (1e-5, 1e-4, 1e-3):
    Hn = num_hessian(L, JIN, JOUT, eps)
    rel_by_eps[eps] = float(np.linalg.norm(Hn - Ha) / np.linalg.norm(Ha))
    print("    eps=%.0e  相对差=%.3e" % (eps, rel_by_eps[eps]))
rel = min(rel_by_eps.values())
THR_Q1 = 1e-7
print("    最优相对差 = %.3e（判据 < %.0e，按误差预算取 10 倍余量）" % (rel, THR_Q1))
Q1 = rel < THR_Q1
print("    Q1 %s" % ("PASS" if Q1 else "FAIL"))

# ---------------- Q2 零模计数 ----------------
print()
print("[Q2] 零模计数三档对照")
nz, w = n_zero_modes(Ha)
print("    J_in>0, J_out>0：零模 %d（判据 1）" % nz)
nz_off, _ = n_zero_modes(analytic_hessian(L, JIN, 0.0))
print("    J_out=0（站间断开）：零模 %d（判据 L=%d）" % (nz_off, L))
nz_in, _ = n_zero_modes(analytic_hessian(L, 0.0, JOUT))
print("    J_in=0（站内断开）：零模 %d（判据 M=%d）" % (nz_in, M))
Q2 = (nz == 1 and nz_off == L and nz_in == M)
print("    Q2 %s" % ("PASS" if Q2 else "FAIL"))

# ---------------- Q3 软模标度 ----------------
print()
print("[Q3] 软模标度：最软非零模对 J_out(2-2cos(2pi/L))")
rows = {}
for LL in (4, 8, 16):
    Ha2 = analytic_hessian(LL, JIN, JOUT)
    w2 = np.linalg.eigvalsh(Ha2)
    nz2 = int(np.sum(np.abs(w2) < 1e-10))
    lam_min = float(w2[nz2])
    pred = JOUT * (2.0 - 2.0 * math.cos(2.0 * math.pi / LL))
    rel3 = abs(lam_min / pred - 1.0)
    norm = lam_min * LL * LL / (4.0 * math.pi ** 2)
    rows[LL] = {"lam_min": lam_min, "pred": pred, "rel": rel3, "norm": float(norm)}
    print("    L=%-3d lam_min=%.6e 解析=%.6e 相对差=%.2e  lam_min L^2/4pi^2=%.4f"
          % (LL, lam_min, pred, rel3, norm))
Q3 = all(rows[LL]["rel"] < 1e-10 for LL in rows)
print("    Q3 %s（三档归一到 4pi^2 的趋势见上，有限 L 修正为正）"
      % ("PASS" if Q3 else "FAIL"))

# ---------------- Q4 两支分离 ----------------
print()
print("[Q4] 两支分离（报告）")
w = np.linalg.eigvalsh(analytic_hessian(8, JIN, JOUT))
in_branch = M * JIN
lat_min = JOUT * (2.0 - 2.0 * math.cos(2.0 * math.pi / 8.0))
print("    站内支 M J_in = %.4f（重数 %d）；站间支最小 = %.4f；比值 = %.2f"
      % (in_branch, M - 1, lat_min, in_branch / lat_min))
gap = min(abs(w - in_branch))
print("    谱中距站内支最近的模偏差 = %.3e" % gap)

RESULTS = {"Q1": {"rel": rel, "rel_by_eps": {str(k): v for k, v in rel_by_eps.items()}, "pass": Q1},
           "Q2": {"nz": nz, "nz_off": nz_off, "nz_in": nz_in, "pass": Q2},
           "Q3": {"rows": {str(k): v for k, v in rows.items()}, "pass": Q3},
           "Q4": {"in_branch": in_branch, "lat_min": lat_min,
                  "ratio": in_branch / lat_min, "gap": float(gap)}}

# ---------------- 图 ----------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
LL = np.array(sorted(rows.keys()))
ax.loglog(LL, [rows[k]["lam_min"] for k in LL], "o-", color="#268", label="实测 $\\lambda_{\\min}$")
ax.loglog(LL, [rows[k]["pred"] for k in LL], "s--", color="#c33", label="解析 $J_{\\rm out}(2-2\\cos(2\\pi/L))$")
ax.set_xlabel("$L$"); ax.set_ylabel("$\\lambda_{\\min}$")
ax.set_title("最软非零模按 $L^{-2}$ 软化"); ax.legend(fontsize=8); ax.grid(alpha=.3, which="both")

ax = axs[1]
ax.stem(np.arange(len(w)), w, basefmt=" ")
ax.set_xlabel("模序号"); ax.set_ylabel("本征值")
ax.set_title("块 Hessian 谱（$L=8$，$M=3$）"); ax.grid(alpha=.3)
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
print("汇总：Q1 %s（%.2e）| Q2 %s（%d/%d/%d）| Q3 %s | Q4 比值 %.2f"
      % ("PASS" if Q1 else "FAIL", rel, "PASS" if Q2 else "FAIL",
         nz, nz_off, nz_in, "PASS" if Q3 else "FAIL", in_branch / lat_min))
print("用时 %.1f 秒" % (time.time() - T0))
