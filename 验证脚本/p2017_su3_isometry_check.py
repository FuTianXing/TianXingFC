# -*- coding: utf-8 -*-
"""第 2017 号：P3-24 余项之二——映射完备性（是否为 CP^2 等距变换）。

判据（M1 至 M4）：
  M1 「完备」的定义：存在 U in SU(3) 使三态被映到三标准基矢（等距变换）。
  M2 充要条件：三态须正交归一（U 保内积）；第 2015 号已测三态非正交。
  M3 Procrustes 残差：求最优 U（SU(3)）最小化 ||U V - W||_F，原始三态与
      正交化后各算一次；原始残差显著非零则无精确等距。
  M4 结论：映射完备性判否——P3-31 映射列不是 CP^2 等距变换，是「张成加正交化」；
      正交化代价 0.79 是这一判否的量度。

装置：沿用 p3_31_mapping.py 的三态定义，只加 Procrustes 计算。秒级。
"""
import importlib.util
import os
import numpy as np

ROOT = r"D:\software\TianXingFC"
SRC = os.path.join(ROOT, "验证脚本", "p3_31_mapping.py")

spec = importlib.util.spec_from_file_location("p3_31", SRC)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def procrustes_su3(Vs, W):
    """min_{U in SU(3)} ||U Vs - W||_F，返回 U 与残差。"""
    M = W @ Vs.conj().T
    U0, S, Vh = np.linalg.svd(M)
    U = U0 @ Vh
    det = np.linalg.det(U)
    # 修正到 det=1：翻转最小奇异方向
    if det.real < 0:
        U0 = U0.copy()
        U0[:, -1] *= -1
        U = U0 @ Vh
        det = np.linalg.det(U)
    U = U * det ** (-1.0 / 3.0)
    resid = float(np.linalg.norm(U @ Vs - W))
    return U, resid


def gram_schmidt(vectors):
    n = len(vectors)
    Q = np.zeros((n, n), dtype=complex)
    for j in range(n):
        w = vectors[j].astype(complex).copy()
        for i in range(j):
            w = w - np.vdot(Q[:, i], w).real * Q[:, i]
        Q[:, j] = w / np.linalg.norm(w)
    return Q


def main():
    print("=" * 72)
    print("第 2017 号  P3-24 余项之二：映射完备性（CP^2 等距）")
    print("=" * 72)

    s = mod.relax_sigma(mod.init_sigma(mod.N // 4, mod.N // 4 + mod.N // 2))
    walls, ww, lev, reps = mod.carrier_positions(s)
    keys = ['Z_bulk', 'X_w0left', 'Y_w1right']
    vs = np.array([mod.normalize(mod.local_state(s, reps[k])) for k in keys])
    # V 的列是三个态（3x3 实矩阵）
    V = vs.T.copy()
    W = np.eye(3, dtype=complex)  # 标准三基矢

    print("三态（列）：")
    for i, k in enumerate(keys):
        print("  %-9s (%.4f, %.4f, %.4f)" % (k, V[0, i], V[1, i], V[2, i]))

    # M2：正交归一性
    G = V.conj().T @ V
    off = max(abs(G[0, 1]), abs(G[0, 2]), abs(G[1, 2]))
    print("\n[M2] 三态 Gram 非对角最大 = %.6f（正交要求 < 1e-12）→ %s" % (
        off, "过" if off < 1e-12 else "否（非正交）"))

    # M3：Procrustes
    U, resid_raw = procrustes_su3(V, W)
    print("\n[M3] 原始三态的 Procrustes 残差 = %.6f" % resid_raw)
    print("     最优 U（det=%.6f）：" % np.linalg.det(U).real)
    for row in U:
        print("     [% .4f % .4f % .4f]" % tuple(row.real))

    # 对照：正交化后
    Q = gram_schmidt([V[:, i] for i in range(3)])
    Uq, resid_q = procrustes_su3(Q, W)
    print("\n[对照] 正交化后残差 = %.2e（机器零要求 < 1e-12）" % resid_q)
    print("       正交化代价（第 2015 号）= 0.79")

    print("\n[M1/M4] 判据与结论")
    print("  「完备」= 存在 U in SU(3) 使三态映到三标准基矢（等距）。")
    print("  充要条件是三态正交归一；实测非对角最大 %.4f，非零。" % off)
    print("  原始三态无精确 SU(3) 等距：残差 %.4f（正交化后 %.1e）。" % (resid_raw, resid_q))
    print("  映射完备性判否：P3-31 映射列不是 CP^2 等距变换，是「张成加正交化」；")
    print("  正交化代价 0.79 是这一判否的量度，读法须在此限定下写。")


if __name__ == "__main__":
    main()
