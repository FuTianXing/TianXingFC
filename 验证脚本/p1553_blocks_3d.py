# -*- coding: utf-8 -*-
"""
第 1553 号：P1 模式内部结构的三维推广——块 Hessian、零模三档与余维数公式

背景
----
第 1544 号在周期链上交付了块 Hessian：H = J_in (I_L ⊗ L_in) + J_out (L_lat ⊗ I_M)，
零模计数三档（1/L/M）、站内支与站间支谱相加、最软模按 L^-2 软化。
第 1494 号在三维标量格上给了 L^-2 软化与余维数 2L^3+1。
本轮把两者合并：三维周期立方格 L^3 站 × 每站 M 模，自由度 3L^3M 量级。

理论期望（判据之前先立）
------------------------
能量取相位差形式（站内全连接 J_in、站间同模最近邻 J_out），锁定点 theta=0 的
Hessian 为
  H = J_in (I_{L^3} ⊗ L_in) + J_out (L_cub ⊗ I_M),
L_cub 为三维立方格 Laplacian（对角 6、六个近邻 -1），谱
  lambda = J_in lambda^in_a + J_out lambda^cub_k,
  lambda^cub_k = 6 - 2cos k_x - 2cos k_y - 2cos k_z.
故零模 1 个；站内支 M-1 个常数模 M J_in；站间支 L^3-1 个，最软为
J_out (2-2cos(2pi/L))（单方向最小动量），仍按 L^-2 软化。

余维数（独立环数）的块公式：总边数
  E = L^3 M(M-1)/2 + 3 L^3 M,
顶点数 D = L^3 M，连通图下余维数 = E - D + 1 = L^3 [ M(M-1)/2 + 2M ] + 1。
M=1 时回退到 1494 的 2L^3+1。

判据
----
R1 块矩阵核对（主判据）：L=3、M=3（D=81）从能量函数有限差分算 Hessian，
   对解析块矩阵的 Frobenius 相对差最优 < 1e-7（eps 三档扫描，误差预算同 1544）。
R2 零模计数三档：全连通 1；断开站间 L^3；断开站内 M。
R3 软模标度：L=3、4、5 的最软非零模对 J_out(2-2cos(2pi/L)) 的相对差 < 1e-10，
   并报 lambda_min L^2 的收敛趋势。
R4 余维数（报告）：关联矩阵秩给环数，与 L^3[M(M-1)/2+2M]+1 对照，M=1 回退 2L^3+1。

运行：python 验证脚本/p1553_blocks_3d.py（确定性，约 1 分钟）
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

IMG = r"D:\software\TianXingFC\images\p1553_blocks_3d.png"
OUT = r"D:\software\TianXingFC\_tools\_p1553_results.json"

T0 = time.time()
JIN = 1.0
JOUT = 0.5
NEI = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def energy(th, jin, jout):
    """th 形状 (L,L,L,M)，相位差形式。"""
    e = 0.0
    M = th.shape[-1]
    for a in range(M):
        for b in range(a + 1, M):
            e += jin * float(np.sum(1.0 - np.cos(th[..., a] - th[..., b])))
    for ax in range(3):
        e += jout * float(np.sum(1.0 - np.cos(np.roll(th, -1, axis=ax) - th)))
    return e


def num_hessian(L, M, jin, jout, eps):
    D = L ** 3 * M
    H = np.zeros((D, D))
    base = np.zeros((L, L, L, M))

    def setp(th, i, delta):
        """把第 i 个自由度加 delta（调用方传 +eps、-2*eps 这类增量本身）。"""
        n, a = divmod(i, M)
        x = n // (L * L)
        y = (n // L) % L
        z = n % L
        th[x, y, z, a] += delta

    for i in range(D):
        setp(base, i, +eps)
        vp = energy(base, jin, jout)
        setp(base, i, -2 * eps)
        vm = energy(base, jin, jout)
        setp(base, i, +eps)
        H[i, i] = (vp - 2 * energy(base, jin, jout) + vm) / (eps * eps)
        for j in range(i + 1, D):
            setp(base, i, +eps)
            setp(base, j, +eps)
            vpp = energy(base, jin, jout)
            setp(base, j, -2 * eps)
            vpm = energy(base, jin, jout)
            setp(base, i, -2 * eps)
            vmm = energy(base, jin, jout)
            setp(base, j, +2 * eps)
            vmp = energy(base, jin, jout)
            setp(base, i, +eps)
            setp(base, j, -eps)
            H[i, j] = H[j, i] = (vpp - vpm - vmp + vmm) / (4 * eps * eps)
    return H


def cub_laplacian(L):
    n = L ** 3
    A = np.zeros((n, n))
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = (x * L + y) * L + z
                A[i, i] = 6.0
                for dx, dy, dz in NEI:
                    j = (((x + dx) % L) * L + (y + dy) % L) * L + (z + dz) % L
                    A[i, j] = -1.0
    return A


def lin_laplacian(M):
    A = np.full((M, M), -1.0)
    np.fill_diagonal(A, M - 1.0)
    return A


def analytic_hessian(L, M, jin, jout):
    return (jin * np.kron(np.eye(L ** 3), lin_laplacian(M))
            + jout * np.kron(cub_laplacian(L), np.eye(M)))


def n_zero(w, thr=1e-10):
    return int(np.sum(np.abs(w) < thr))


print("=" * 78)
print("第 1553 号：P1 模式内部结构的三维推广")
print("=" * 78)

# ---------------- R1 块矩阵核对 ----------------
print()
print("[R1] 有限差分对解析块矩阵（L=3, M=3, D=81, J_in=1.0, J_out=0.5）")
Ha = analytic_hessian(3, 3, JIN, JOUT)
rel_by_eps = {}
for eps in (1e-5, 1e-4, 1e-3):
    Hn = num_hessian(3, 3, JIN, JOUT, eps)
    rel_by_eps[eps] = float(np.linalg.norm(Hn - Ha) / np.linalg.norm(Ha))
    print("    eps=%.0e  相对差=%.3e" % (eps, rel_by_eps[eps]))
rel = min(rel_by_eps.values())
THR = 1e-7
print("    最优 = %.3e（判据 < %.0e）" % (rel, THR))
R1 = rel < THR
print("    R1 %s" % ("PASS" if R1 else "FAIL"))

# ---------------- R2 零模 ----------------
print()
print("[R2] 零模计数三档")
nz = n_zero(np.linalg.eigvalsh(analytic_hessian(3, 3, JIN, JOUT)))
nz_off = n_zero(np.linalg.eigvalsh(analytic_hessian(3, 3, JIN, 0.0)))
nz_in = n_zero(np.linalg.eigvalsh(analytic_hessian(3, 3, 0.0, JOUT)))
print("    全连通 %d（判据 1）；断开站间 %d（判据 L^3=27）；断开站内 %d（判据 M=3）"
      % (nz, nz_off, nz_in))
R2 = (nz == 1 and nz_off == 27 and nz_in == 3)
print("    R2 %s" % ("PASS" if R2 else "FAIL"))

# ---------------- R3 软模 ----------------
print()
print("[R3] 软模标度（M=3, J_in=1.0, J_out=0.5）")
rows = {}
for LL in (3, 4, 5):
    w = np.linalg.eigvalsh(analytic_hessian(LL, 3, JIN, JOUT))
    nzL = n_zero(w)
    lam_min = float(w[nzL])
    pred = JOUT * (2.0 - 2.0 * math.cos(2.0 * math.pi / LL))
    relL = abs(lam_min / pred - 1.0)
    norm = lam_min * LL * LL / (4.0 * math.pi ** 2)
    rows[LL] = {"lam_min": lam_min, "pred": pred, "rel": relL, "norm": float(norm)}
    print("    L=%d lam_min=%.6e 解析=%.6e 相对差=%.2e  lam_min L^2/4pi^2=%.4f"
          % (LL, lam_min, pred, relL, norm))
R3 = all(rows[LL]["rel"] < 1e-10 for LL in rows)
print("    R3 %s" % ("PASS" if R3 else "FAIL"))

# ---------------- R4 余维数 ----------------
print()
print("[R4] 余维数（关联矩阵秩给环数）")
rows4 = {}
for LL, MM in ((2, 1), (2, 3), (3, 1), (3, 3)):
    D = LL ** 3 * MM
    e_in = LL ** 3 * MM * (MM - 1) // 2
    e_lat = 3 * LL ** 3 * MM
    E = e_in + e_lat
    # 关联矩阵
    B = np.zeros((D, E))
    col = 0
    # 站内边
    for n in range(LL ** 3):
        for a in range(MM):
            for b in range(a + 1, MM):
                B[n * MM + a, col] = 1.0
                B[n * MM + b, col] = -1.0
                col += 1
    # 站间边（每模、每方向、每站）
    for n in range(LL ** 3):
        x = n // (LL * LL)
        y = (n // LL) % LL
        z = n % LL
        for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            m = (((x + dx) % LL) * LL + (y + dy) % LL) * LL + (z + dz) % LL
            for a in range(MM):
                B[n * MM + a, col] = 1.0
                B[m * MM + a, col] = -1.0
                col += 1
    assert col == E, (col, E)
    rank = int(np.linalg.matrix_rank(B, tol=1e-9))
    cyc = E - rank
    pred = LL ** 3 * (MM * (MM - 1) // 2 + 2 * MM) + 1
    rows4[(LL, MM)] = {"D": D, "E": E, "rank": rank, "cyc": cyc, "pred": pred}
    print("    L=%d M=%d  D=%3d E=%4d rank=%3d 环数=%4d 公式=%4d %s"
          % (LL, MM, D, E, rank, cyc, pred, "OK" if cyc == pred else "MISMATCH"))
R4 = all(rows4[k]["cyc"] == rows4[k]["pred"] for k in rows4)
print("    R4 %s" % ("PASS" if R4 else "FAIL"))

RESULTS = {"R1": {"rel": rel, "by_eps": {str(k): v for k, v in rel_by_eps.items()}, "pass": R1},
           "R2": {"nz": nz, "nz_off": nz_off, "nz_in": nz_in, "pass": R2},
           "R3": {"rows": {str(k): v for k, v in rows.items()}, "pass": R3},
           "R4": {"rows": {"%d|%d" % k: v for k, v in rows4.items()}, "pass": R4}}

# ---------------- 图 ----------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
LL = np.array(sorted(rows.keys()))
ax.loglog(LL, [rows[k]["lam_min"] for k in LL], "o-", color="#268", label="实测 $\\lambda_{\\min}$")
ax.loglog(LL, [rows[k]["pred"] for k in LL], "s--", color="#c33",
          label="解析 $J_{\\rm out}(2-2\\cos(2\\pi/L))$")
ax.set_xlabel("$L$"); ax.set_ylabel("$\\lambda_{\\min}$")
ax.set_title("三维块：最软模仍按 $L^{-2}$"); ax.legend(fontsize=8); ax.grid(alpha=.3, which="both")

ax = axs[1]
keys = ["%d|%d" % k for k in rows4]
ax.bar(range(len(keys)), [rows4[k]["cyc"] for k in rows4], color="#268", label="实测环数")
ax.plot(range(len(keys)), [rows4[k]["pred"] for k in rows4], "r_", ms=18, label="公式")
ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys)
ax.set_xlabel("L|M"); ax.set_ylabel("余维数")
ax.set_title("余维数：实测与公式"); ax.legend(fontsize=8); ax.grid(alpha=.3, axis="y")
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
print("汇总：R1 %s（%.2e）| R2 %s（%d/%d/%d）| R3 %s | R4 %s"
      % ("PASS" if R1 else "FAIL", rel, "PASS" if R2 else "FAIL",
         nz, nz_off, nz_in, "PASS" if R3 else "FAIL", "PASS" if R4 else "FAIL"))
print("用时 %.1f 秒" % (time.time() - T0))
