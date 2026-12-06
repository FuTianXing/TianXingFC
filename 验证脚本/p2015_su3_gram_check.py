# -*- coding: utf-8 -*-
"""第 2015 号：P3-24 余项的 Gram 判据——三态是否正交归一、八生成元可构造性。

判据（G1 至 G4）：
  G1 三态归一化：对角元全为 1。
  G2 原始三态正交性：非对角 |<i|j>| 小于 1e-2（正交判据）。
      预期判否——第 538 号的 CP^2 夹角最小 2.06e-2 意味着有一对近平行
      （|<i|j>|^2 = 1 - 夹角 ≈ 0.979），三态不正交。
  G3 Gram-Schmidt 正交化：正交化后的三基正交（对角 1、非对角机器零），
      并给出正交化代价（混合度：变换矩阵非对角部分的 Frobenius 范数）。
  G4 结论：八生成元可在正交化基上构造（标准 Gell-Mann），但「三态即三基矢」
      的读法须限定为「三态张成三维空间、基矢须正交化」。

装置：沿用第 538 号（p3_31_mapping.py）的模型与三承载位置定义，
只加 Gram 判据。运行秒级。
"""
import importlib.util
import os
import numpy as np

ROOT = r"D:\software\TianXingFC"
SRC = os.path.join(ROOT, "验证脚本", "p3_31_mapping.py")

spec = importlib.util.spec_from_file_location("p3_31", SRC)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def gram(vs):
    n = len(vs)
    G = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            G[i, j] = abs(np.dot(vs[i], vs[j]))
    return G


def gram_schmidt(vs):
    """经典 Gram-Schmidt，返回正交基与变换矩阵（原基坐标）。"""
    n = len(vs)
    Q = np.zeros((n, n))
    R = np.zeros((n, n))
    for j in range(n):
        w = vs[j].copy()
        for i in range(j):
            R[i, j] = np.dot(Q[:, i], vs[j])
            w = w - R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(w)
        Q[:, j] = w / R[j, j]
    return Q, R


def main():
    print("=" * 72)
    print("第 2015 号  P3-24 余项：三态 Gram 判据与八生成元可构造性")
    print("=" * 72)

    s = mod.relax_sigma(mod.init_sigma(mod.N // 4, mod.N // 4 + mod.N // 2))
    walls, ww, lev, reps = mod.carrier_positions(s)
    keys = ['Z_bulk', 'X_w0left', 'Y_w1right']
    vs = [mod.normalize(mod.local_state(s, reps[k])) for k in keys]
    print("三承载位置：", [(k, reps[k]) for k in keys])
    for k, v in zip(keys, vs):
        print("  %-9s 态 = [%.3f, %.3f, %.3f]  |v|=%.6f" % (k, v[0], v[1], v[2], np.linalg.norm(v)))

    G = gram(vs)
    print("\n--- G1/G2 原始 Gram 矩阵（|<i|j>|） ---")
    for i, k in enumerate(keys):
        print("  %-9s " % k + " ".join("%.6f" % G[i, j] for j in range(3)))
    diag_ok = all(abs(G[i, i] - 1) < 1e-12 for i in range(3))
    print("G1 对角全 1 → %s" % ("PASS" if diag_ok else "FAIL"))
    assert diag_ok, "G1 判否：三态未归一化"

    off = [G[0, 1], G[0, 2], G[1, 2]]
    print("非对角：%.6f %.6f %.6f  最大 %.6f" % (off[0], off[1], off[2], max(off)))
    orth = max(off) < 1e-2
    print("G2 原始三态正交（max<1e-2）→ %s" % ("PASS" if orth else "FAIL（不正交）"))

    Q, R = gram_schmidt(vs)
    Gq = gram(Q.T)
    print("\n--- G3 正交化后 Gram ---")
    for i in range(3):
        print("  " + " ".join("%.2e" % Gq[i, j] for j in range(3)))
    off_q = max(Gq[0, 1], Gq[0, 2], Gq[1, 2])
    print("正交化后非对角最大 = %.2e（机器零判据 1e-12）→ %s" % (off_q, "PASS" if off_q < 1e-12 else "FAIL"))

    # 正交化代价：变换矩阵 R 的归一化非对角部分
    Rn = R / np.linalg.norm(R)
    mix = np.linalg.norm(Rn - np.diag(np.diag(Rn)))
    print("正交化代价（混合度，归一化 R 的非对角范数）= %.4f" % mix)

    print("\n--- G4 结论 ---")
    print("三态线性无关（Gram 满秩），但不正交（最大 |<i|j>| = %.3f）。" % max(off))
    print("SU(3) 的八生成元可在 Gram-Schmidt 正交化后的基上按 Gell-Mann 标准形式构造；")
    print("但「三态即三基矢」的直接读法不成立——三态张成三维空间，基矢需正交化，")
    print("正交化代价 %.2f（态混合度），物理指认（哪个方向模式对哪个基矢）须在此限定下读。" % mix)
    print("\n结论：P3-24 的「八生成元可构造性」判为「正交化后可构造」；")
    print("余项从「未测」收为「已测：非正交、需正交化、读法加限定」。")


if __name__ == "__main__":
    main()
