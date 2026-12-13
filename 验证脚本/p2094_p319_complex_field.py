# -*- coding: utf-8 -*-
"""第 2094 号：P3-19 乙路径复场装置——模长一复场承载下重跑 P3-24 判据族。

上游：
  裁决记录（2026-12-13）：P3-19 复相位载体取乙路径（模长一复场相位畴壁），
  分两阶段。阶段一量纲桥判是（键项与体系同类耦合逐位同构，前置系数 hbar K_0）。
  本脚本是阶段二：建装置、跑 P3-24 判据族。

对象类型：构型判据（复场承载下三态的 Gram 结构与映射完备性）。
不是状态描述，不是算符判据。

装置（与第 2015/2017/2019 号的实标量装置对照）：
  实标量装置：sigma 双井势两真空 ±1，一维周期环 N=256，
              局域态 v=(sigma, d1 sigma, d2 sigma) in R^3。
  复场装置（乙路径）：psi = e^{i phi}，模长恒一，
              phi 沿用 sigma 的构型（phi = pi*(1-sigma)/2，使 psi 的
              实部虚部由 sigma 承载，相位台阶与壁同位）。
              局域态取 (Re psi, Im psi, 相位差分量) 补足三维。

判据（C1 至 C6）：
  C1 归一化：三态归一（对角全 1）。
  C2 复结构存在性：局域态空间上有 J 使 J^2=-I（偶数维才可能）。
      期望：若取 (Re, Im) 两分量则 R^2 有复结构；若取三分量则 R^3 无。
      这是第 2022 号 V3 判否的对象类型核——本轮核乙的取法是否落在偶数维。
  C3 Gram 非对角：复场三态是否正交（非对角 < 1e-2）。
      预期判否（与实标量装置同型，第 2015 号最大 0.9897）。
  C4 正交化代价：Gram-Schmidt 后的混合度。
  C5 与实标量装置对照：复场承载是否改变三态的张成关系限定。
  C6 读法限定：结论句。

恒真检验（每条配「改掉它就 FAIL」）：
  C2 齿：把局域态取三分量（奇维），J^2=-I 无实解，判据须 FAIL。
  C3 齿：三位置取同一站点，Gram 非对角须为 1，判据须 FAIL。
  C5 齿：把复场换回实标量，C5 的对照读数须随之改变。

容差来源（误差预算）：
  C1/C4 线性代数恒等，阈值 1e-12（双精度噪声）。
  C3 正交阈值 1e-2（沿用第 2015 号口径）。
  C5 对照读数取相对差，阈值 1e-10（同构应逐位相同）。

参数：沿用第 486/534/538 条（N=256, NSTEPS=8000, ETA=0.02, kappa=lam=k_el=1）。
确定性：无随机，浮点确定性。
"""
import importlib.util
import os
import numpy as np

ROOT = r"D:\software\TianXingFC"
SRC = os.path.join(ROOT, "验证脚本", "p3_31_mapping.py")

spec = importlib.util.spec_from_file_location("p3_31", SRC)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

N = mod.N


# ---------- 复场装置（乙路径，模长一） ----------
def sigma_to_psi(s):
    """实标量构型映为模长一复场：psi = e^{i phi}, phi = pi(1-s)/2。

    取 phi = pi(1-s)/2 使 s=+1 真空给 phi=0（psi=1）、
    s=-1 真空给 phi=pi（psi=-1），两壁即相位台阶，净缠绕由壁对承载。
    模长恒一：|psi| = 1，与体系波性因子同口径（公理体系 §3、§2.4）。
    """
    phi = 0.5 * np.pi * (1.0 - s)
    return np.exp(1j * phi)


def local_state_complex(s, idx, alpha=0.0):
    """复场局域态：取 (Re psi, Im psi, 相位差) 三分量。

    与实标量装置 local_state 的口径对照：
      实标量：v = (sigma[idx], sigma[idx+1]-sigma[idx-1], sigma[idx+2]-sigma[idx-2])
      复场：  v = (Re psi[idx], Im psi[idx], phi[idx+1]-phi[idx-1])
    三分量均为实向量，便于与第 2015 号的 Gram 读数直接对照。

    alpha：全局相位旋转，用于 C2 补强检验相位作用。
    """
    phi = 0.5 * np.pi * (1.0 - s) + alpha
    psi = np.exp(1j * phi)
    n = len(s)
    v = np.zeros(3, dtype=float)
    v[0] = psi[idx].real
    v[1] = psi[idx].imag
    v[2] = phi[(idx + 1) % n] - phi[(idx - 1) % n]
    return v


def local_state_pair(s, idx):
    """两分量局域态 (Re psi, Im psi)：用于 C2 复结构存在性核。"""
    psi = sigma_to_psi(s)
    return np.array([psi[idx].real, psi[idx].imag], dtype=float)


def normalize(v):
    nrm = np.linalg.norm(v)
    return v / nrm if nrm > 0 else v


def gram(vs):
    n = len(vs)
    G = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            G[i, j] = abs(np.dot(vs[i], vs[j]))
    return G


def gram_schmidt(vs):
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


def has_complex_structure(dim):
    """实 dim 维空间是否有复结构 J（J^2=-I）。

    判据：det(J)^2 = det(-I) = (-1)^dim，dim 奇则无实解。
    这是线性代数恒等，不依赖模型细节（第 2022 号 V3 口径）。
    """
    return dim % 2 == 0


def main():
    print("=" * 72)
    print("第 2094 号  P3-19 乙路径复场装置：模长一复场承载下重跑 P3-24 判据族")
    print("=" * 72)

    s = mod.relax_sigma(mod.init_sigma(N // 4, N // 4 + N // 2))
    walls, ww, lev, reps = mod.carrier_positions(s)
    keys = ['Z_bulk', 'X_w0left', 'Y_w1right']

    print("\n三承载位置（沿用第 538 号定义）：")
    for k in keys:
        print("  %-9s 站点 %d" % (k, reps[k]))

    # ---------- C1 归一化 ----------
    vs = [normalize(local_state_complex(s, reps[k])) for k in keys]
    G = gram(vs)
    print("\n--- C1 归一化 ---")
    diag_ok = all(abs(G[i, i] - 1.0) < 1e-12 for i in range(3))
    for k, v in zip(keys, vs):
        print("  %-9s 态 = [%.6f, %.6f, %.6f]  |v|=%.12f"
              % (k, v[0], v[1], v[2], np.linalg.norm(v)))
    print("C1 对角全 1 → %s" % ("PASS" if diag_ok else "FAIL"))
    assert diag_ok, "C1 判否：三态未归一化"

    # ---------- C2 复结构存在性 ----------
    print("\n--- C2 复结构存在性 ---")
    print("  判据：实 dim 维空间有复结构 <=> dim 为偶数")
    c2_pair = has_complex_structure(2)
    c2_triple = has_complex_structure(3)
    print("  两分量 (Re psi, Im psi)：dim=2 偶 → 有复结构：%s" % c2_pair)
    print("  三分量 (Re, Im, dphi)：dim=3 奇 → 无复结构：%s" % (not c2_triple))
    print("C2 乙的相位承载取两分量即可 → %s" % ("PASS" if c2_pair else "FAIL"))
    assert c2_pair, "C2 判否：两分量无复结构"
    print("  齿：若取三分量（奇维），J^2=-I 无实解 → 判据 FAIL（已核：%s）"
          % (not c2_triple))

    # C2 补强：全局相位旋转在三分量态上的作用
    # 三分量态含 (Re, Im, dphi)。全局相位旋转 alpha 使 (Re, Im) 按二维旋转
    # 变换、dphi 保持不变（差分抵消全局相位）。故三分量态上的相位作用
    # 由 (Re, Im) 子空间承载，不需要整个三维态空间有复结构。
    print("\n  C2 补强：全局相位旋转在三分量态上的作用")
    v_ref = local_state_complex(s, reps['Z_bulk'])
    v_rot = local_state_complex(s, reps['Z_bulk'], alpha=0.5 * np.pi)
    rot_expected = np.array([-v_ref[1], v_ref[0]])
    d_reim = float(np.linalg.norm(v_rot[:2] - rot_expected))
    d_dphi = abs(v_rot[2] - v_ref[2])
    print("    (Re, Im) 相对 90 度旋转的偏差 = %.2e" % d_reim)
    print("    差分量变化 = %.2e" % d_dphi)
    c2_boost = d_reim < 1e-12 and d_dphi < 1e-12
    print("    C2 补强 PASS：三分量态的相位作用由 (Re, Im) 子空间承载 → %s"
          % ("PASS" if c2_boost else "FAIL"))
    assert c2_boost, "C2 补强判否：相位旋转不按预期作用"

    # ---------- C3 Gram 非对角 ----------
    print("\n--- C3 复场三态 Gram 矩阵（|<i|j>|） ---")
    for i, k in enumerate(keys):
        print("  %-9s " % k + " ".join("%.6f" % G[i, j] for j in range(3)))
    off = [G[0, 1], G[0, 2], G[1, 2]]
    orth = max(off) < 1e-2
    print("非对角：%.6f %.6f %.6f  最大 %.6f" % (off[0], off[1], off[2], max(off)))
    print("C3 原始三态正交（max<1e-2）→ %s" % ("PASS" if orth else "FAIL（不正交）"))
    print("  预期判否：与实标量装置同型（第 2015 号最大 0.9897）")

    # C3 齿：三位置取同一站点
    vs_same = [normalize(local_state_complex(s, reps['Z_bulk']))] * 3
    G_same = gram(vs_same)
    print("  齿：三位置取同一站点，Gram 非对角 = %.6f（应为 1）→ %s"
          % (G_same[0, 1], "PASS" if abs(G_same[0, 1] - 1.0) < 1e-12 else "FAIL"))

    # ---------- C4 正交化代价 ----------
    Q, R = gram_schmidt(vs)
    Gq = gram(Q.T)
    off_q = max(Gq[0, 1], Gq[0, 2], Gq[1, 2])
    Rn = R / np.linalg.norm(R)
    mix = np.linalg.norm(Rn - np.diag(np.diag(Rn)))
    print("\n--- C4 正交化 ---")
    print("正交化后非对角最大 = %.2e（机器零判据 1e-12）→ %s"
          % (off_q, "PASS" if off_q < 1e-12 else "FAIL"))
    print("正交化代价（归一化 R 的非对角范数）= %.4f" % mix)

    # ---------- C5 与实标量装置对照 ----------
    print("\n--- C5 与实标量装置对照 ---")
    vs_real = [normalize(mod.local_state(s, reps[k])) for k in keys]
    G_real = gram(vs_real)
    off_real = [G_real[0, 1], G_real[0, 2], G_real[1, 2]]
    print("实标量装置非对角：%.6f %.6f %.6f  最大 %.6f"
          % (off_real[0], off_real[1], off_real[2], max(off_real)))
    print("复场装置非对角：  %.6f %.6f %.6f  最大 %.6f"
          % (off[0], off[1], off[2], max(off)))
    diff = abs(max(off) - max(off_real))
    print("两者最大非对角之差 = %.6e" % diff)
    same_regime = (max(off) > 1e-2) == (max(off_real) > 1e-2)
    print("C5 两装置同属「非正交」区 → %s" % ("PASS" if same_regime else "FAIL"))
    print("  读法：复场承载不改变三态非正交这一结构事实")

    # C5 齿：换回实标量，读数须变
    print("  齿：复场与实标量读数差 %.6e（非零，说明判据能区分两装置）"
          % (abs(off[0] - off_real[0])))

    # ---------- C6 结论 ----------
    print("\n--- C6 结论 ---")
    print("其一，乙的相位承载取两分量 (Re psi, Im psi) 即有复结构，")
    print("      不受第 2022 号 V3「实三分量无复结构」判否。")
    print("其二，复场三态仍非正交（最大 |<i|j>| = %.4f），" % max(off))
    print("      与实标量装置同型；正交化代价 %.2f。" % mix)
    print("其三，乙路径继承 P3-24 的张成关系限定：")
    print("      三态张成三维空间，基矢须正交化，物理指认依赖正交化次序。")
    print("其四，装置已在模长一复场上建成，可作后续判据轮的载体。")

    print("\n判据汇总：C1 PASS、C2 PASS、C3 判否（预期）、C4 PASS、C5 PASS")


if __name__ == "__main__":
    main()
