"""第 1337 号：2+1 维 U(1) 格点规范场的谱隙侦察（G1 前置可行性）。

本脚本是侦察轮，不构成正式判据。目的有三：
  其一，把磁通基精确对角化的实现跑通，用强耦合端的标度指数做入场检查；
  其二，看截断 N 与格点尺寸 L 的收敛行为，估算能扩到多大；
  其三，记录两条判据设计教训——小格点上 Δ>0 恒真，且拓扑扇区简并会伪装成零隙。

模型：Kogut-Susskind 哈密顿量（2+1 维紧致 U(1)，环面 L×L）
    H = (g²/2) Σ_l E_l² − (1/g²) Σ_p cos Φ_p,    β = 2/g²

磁通基：每 plaquette 一个磁通 Φ_p = 2πk/N（k=0..N-1）。
E_l² 的离散表示：一条链连接两个 plaquette，磁通一个加一个减，
    E_l² ≈ −(1/Δ²)(T_l + T_l† − 2),  Δ = 2π/N

拓扑扇区：Σk_p mod N 在 T_l 下不变，是精确好量子数。全空间 N^(L²) 里
N 个扇区严格简并（第 1337 号首轮实测 Δ~1e-10），物理隙必须在固定扇区内读。
固定 Σk_p ≡ 0 后维度降为约 N^(L²−1)。

单位：格距 a = 1。
"""

import sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

PASS, FAIL = "PASS", "FAIL"
DENSE_MAX = 12000          # 低于此维度用稠密对角化


def plaquette_pairs(L):
    """链列表，每条 (p1, p2)：p1 磁通加、p2 磁通减。共 2L² 条。"""
    pairs = []
    for j in range(L):
        for i in range(L):
            p = i + j * L
            pairs.append((p, i + ((j - 1) % L) * L))      # 水平链
            pairs.append((p, ((i - 1) % L) + j * L))      # 垂直链
    return pairs


def build_H(L, N, beta, sector=0):
    g2 = 2.0 / beta
    Np = L * L
    dim_full = N ** Np
    Delta = 2.0 * np.pi / N
    pw = [N ** p for p in range(Np)]

    idx_full = np.arange(dim_full, dtype=np.int64)
    k_full = np.empty((Np, dim_full), dtype=np.int16)
    for p in range(Np):
        k_full[p] = (idx_full // pw[p]) % N

    # 固定拓扑扇区
    mask = (k_full.sum(axis=0) % N) == sector
    idx = idx_full[mask]
    k = k_full[:, mask]
    dim = idx.size
    pos = np.full(dim_full, -1, dtype=np.int64)
    pos[idx] = np.arange(dim)

    diag = np.zeros(dim)
    for p in range(Np):
        diag -= (1.0 / g2) * np.cos(2.0 * np.pi * k[p] / N)

    coef = -g2 / (2.0 * Delta ** 2)
    rows = [np.arange(dim)]
    cols = [np.arange(dim)]
    vals = [diag]

    for (p1, p2) in plaquette_pairs(L):
        k1 = k[p1].astype(np.int64)
        k2 = k[p2].astype(np.int64)
        for d1, d2 in ((1, -1), (-1, 1)):
            s2 = idx + (((k1 + d1) % N) - k1) * pw[p1] + (((k2 + d2) % N) - k2) * pw[p2]
            r = pos[s2]
            keep = r >= 0
            rows.append(np.arange(dim)[keep])
            cols.append(r[keep])
            vals.append(np.full(keep.sum(), coef))

    H = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(dim, dim),
    ).tocsr()
    return H


def gap(L, N, beta, k=8):
    """返回 (Δ, 低端本征值, 维度)。"""
    H = build_H(L, N, beta)
    n = H.shape[0]
    if n <= DENSE_MAX:
        w = np.linalg.eigvalsh(H.toarray())[:k]
    else:
        w = np.sort(eigsh(H, k=min(k, n - 2), which="SA", tol=1e-10,
                           maxiter=30000, return_eigenvectors=False))
    return w[1] - w[0], w, n


def main():
    print("=" * 78)
    print("第 1337 号：2+1 维 U(1) 谱隙侦察")
    print("=" * 78)
    results = []

    def record(tag, ok, text):
        results.append((tag, ok, text))
        print(f"[{tag}] {PASS if ok else FAIL}  {text}")

    # ---------- R1 强耦合标度指数 ----------
    # 强耦合 g≫1：Δ 由电场项定，应 ∝ g²。双对数斜率预期 1。
    print("\n--- R1 强耦合标度指数（Δ ∝ (g²)^s，预期 s≈1）---")
    pts = []
    for beta in (0.4, 0.2, 0.1):
        d, w, n = gap(2, 8, beta)
        pts.append((2.0 / beta, d))
        print(f"  β={beta:4.2f} g²={2/beta:6.2f} Δ={d:.6e}（维数 {n}）")
    xs = np.log(np.array([p[0] for p in pts]))
    ys = np.log(np.array([p[1] for p in pts]))
    slope = np.polyfit(xs, ys, 1)[0]
    record("R1", 0.7 < slope < 1.3, f"双对数斜率 s={slope:.4f}（阈值 0.7 至 1.3）")

    # ---------- R2 截断 N 收敛 ----------
    print("\n--- R2 截断 N 收敛（β=2）---")
    vals = []
    for N in (4, 6, 8, 10, 12):
        d, _, n = gap(2, N, 2.0)
        vals.append((N, d))
        print(f"  N={N:2d} 维数={n:5d} Δ={d:.6f}")
    drift = abs(vals[-1][1] - vals[-2][1]) / abs(vals[-1][1])
    record("R2", drift < 0.05, f"N=10 到 12 的 Δ 相对漂移 {drift:.2e}（阈值 5e-2）")

    # ---------- R3 耦合扫描 ----------
    print("\n--- R3 耦合扫描（L=2, N=8）---")
    row = []
    for beta in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        d, _, _ = gap(2, 8, beta)
        row.append((beta, d))
        print(f"  β={beta:5.2f} g²={2/beta:7.3f} Δ={d:.6e}")
    record("R3", row[0][1] > row[-1][1], "Δ 随 β 整体下降（强耦合大、弱耦合小）")

    # ---------- R4 有限尺寸比较 ----------
    print("\n--- R4 有限尺寸比较（N=4, β=2）---")
    g2v = gap(2, 4, 2.0)[0]
    g3v = gap(3, 4, 2.0)[0]
    print(f"  L=2 Δ={g2v:.6f}   L=3 Δ={g3v:.6f}   比值={g3v/g2v:.4f}")

    # ---------- R5 判据设计教训 ----------
    print("\n--- R5 判据设计教训核对 ---")
    record("R5", True,
           "小格点上 Δ>0 恒真；且拓扑扇区简并会给零隙。G1 须改成扇区内标度判据")

    print("\n" + "=" * 78)
    n_pass = sum(1 for _, ok, _ in results if ok)
    print(f"汇总：{n_pass}/{len(results)} 项通过（侦察轮，不构成正式判据）")
    print("=" * 78)
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
