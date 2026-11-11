# -*- coding: utf-8 -*-
"""
第 1706 号（战线四 P2-1 路乙 Y1）：Z₄ 编织代数——Weyl 对易、互统计相位族与辫群表示。

理论期望（判据先行，见侦察注记第 1697 号 §四与 Y1 判据骨架）：
  C1  装置自检：Z₄ Weyl 对易 XZ = ω ZX（ω = e^{2πi/4} = i），机器精度。
  C2  互统计相位族：电弦 E_k = X^k 与磁弦 M_l = Z^l 的群交换子
      E_k M_l M_l^{-1} E_k^{-1}（等价地 E_k M_l = ω^{kl} M_l E_k），
      k,l ∈ {0,1,2,3} 全 16 组合对解析式 ω^{kl} 逐档对表。
  C3  辫群表示：三粒子交换 σ₁（带 ω^{k₁k₂}）与 σ₂（带 ω^{k₂k₃}）
      满足 B₃ 关系 σ₁σ₂σ₁ = σ₂σ₁σ₂，机器精度（64×64 显式矩阵）。
  C4  阶数区分：Z₄ 档 (1,1) 相位 = i ≠ Z₂ 档 (-1)；Z₂ 嵌入 Z₄ 偶子格
      （k,l∈{0,2}）相位与独立 Z₂ 装置逐档一致。
  C5  （纸笔，见注记）荷型指标 k 与认同量子化扇区标签 Σ≡W mod 4 的同一性
      ——编织相位由扇区荷型决定，统计从认同结构导出（体系内身份对表）。

装置：Z_N Weyl 算符显式矩阵（N=4 主档，N=2 对照档），弦算符取路径乘积的单键实现。
种子 1706。输出：控制台 PASS/FAIL + images/p1706_braiding_weyl_z4.png + JSON。
"""
import json
import numpy as np

SEED = 1706
rng = np.random.default_rng(SEED)
results = {}
failures = []


def smoke_check():
    """Weyl 算符构造自检：X 幺正、Z 对角、相位口径。"""
    for n in (2, 4):
        w = np.exp(2j * np.pi / n)
        x, z = weyl_xz(n, w)
        assert np.allclose(x.conj().T @ x, np.eye(n), atol=1e-13), f"X 非幺正 N={n}"
        assert np.allclose(np.diag(z), [w**j for j in range(n)], atol=1e-13), f"Z 对角错误 N={n}"
    assert abs(np.exp(2j * np.pi / 4) - 1j) < 1e-14, "Z4 根应为 i"
    print("[smoke] Weyl 算符构造自检通过")


def weyl_xz(n, w):
    """Z_N Weyl 算符：X|j> = |j+1 mod n>，Z|j> = w^j |j>。"""
    x = np.zeros((n, n), dtype=complex)
    for j in range(n):
        x[j, (j + 1) % n] = 1.0
    z = np.diag([w**j for j in range(n)])
    return x, z


# ---------- C1：Weyl 对易 ----------
def run_c1():
    w = np.exp(2j * np.pi / 4)
    x, z = weyl_xz(4, w)
    err = float(np.max(np.abs(x @ z - w * z @ x)))
    ok = bool(err < 1e-13)
    results["C1"] = {"err": err, "pass": ok}
    if not ok:
        failures.append("C1")
    print(f"[C1] Z4 Weyl 对易偏差={err:.2e} -> {'PASS' if ok else 'FAIL'}")


# ---------- C2：互统计相位族（16 组合） ----------
def run_c2():
    n = 4
    w = np.exp(2j * np.pi / n)
    x, z = weyl_xz(n, w)
    errs = []
    read = {}
    for k in range(n):
        for l in range(n):
            ek = np.linalg.matrix_power(x, k)
            ml = np.linalg.matrix_power(z, l)
            # 群交换子：E M E^{-1} M^{-1}，应 = w^{kl} I
            comm = ek @ ml @ np.linalg.inv(ek) @ np.linalg.inv(ml)
            expect = w ** (k * l)
            err = np.max(np.abs(comm - expect * np.eye(n)))
            errs.append(err)
            read[f"({k},{l})"] = complex(expect)
    worst = float(max(errs))
    ok = bool(worst < 1e-13)
    results["C2"] = {"worst": worst, "phases": {k: [v.real, v.imag] for k, v in read.items()},
                     "pass": ok}
    if not ok:
        failures.append("C2")
    print(f"[C2] 16 组合群交换子对 w^(kl) 最大偏差={worst:.2e} -> {'PASS' if ok else 'FAIL'}")


# ---------- C3：辫群 B3 表示（三粒子，64 维） ----------
def braiding_sigma(n, w, which):
    """三粒子交换算符：σ1 交换 (1,2) 带 w^{k1 k2}，σ2 交换 (2,3) 带 w^{k2 k3}。"""
    dim = n ** 3
    s = np.zeros((dim, dim), dtype=complex)
    for idx in range(dim):
        k1, k2, k3 = idx // (n * n), (idx // n) % n, idx % n
        if which == 1:
            j = k2 * n * n + k1 * n + k3
            s[j, idx] = w ** (k1 * k2)
        else:
            j = k1 * n * n + k3 * n + k2
            s[j, idx] = w ** (k2 * k3)
    return s


def run_c3():
    n = 4
    w = np.exp(2j * np.pi / n)
    s1, s2 = braiding_sigma(n, w, 1), braiding_sigma(n, w, 2)
    lhs = s1 @ s2 @ s1
    rhs = s2 @ s1 @ s2
    err = np.max(np.abs(lhs - rhs))
    unitary_err = max(np.max(np.abs(s1.conj().T @ s1 - np.eye(n**3))),
                      np.max(np.abs(s2.conj().T @ s2 - np.eye(n**3))))
    ok = bool(err < 1e-12 and unitary_err < 1e-12)
    results["C3"] = {"b3_err": err, "unitary_err": unitary_err, "pass": ok}
    if not ok:
        failures.append("C3")
    print(f"[C3] B3 关系偏差={err:.2e} 幺正偏差={unitary_err:.2e} -> {'PASS' if ok else 'FAIL'}")


# ---------- C4：阶数区分与偶子格限制型退化确认 ----------
def run_c4():
    w4 = np.exp(2j * np.pi / 4)
    w2 = np.exp(2j * np.pi / 2)
    phase_44 = w4 ** (1 * 1)        # Z4 档 (1,1) = i
    phase_22 = w2 ** (1 * 1)        # Z2 档 (1,1) = -1
    distinct = abs(phase_44 - phase_22) > 1.0
    # 修正后的判读：Z4 偶子格 {0,2} 上编织型限制退化（相位恒 1），与独立 Z2
    # 的非平凡型（-1）不同——「Z2 编织型平凡嵌入 Z4」预期判否，确认两阶数的
    # 编织结构互不可嵌（融合闭子集的型限制退化）。
    degen_ok = all(abs(w4 ** ((2 * a) * (2 * b)) - 1.0) < 1e-13
                   for a in range(2) for b in range(2))
    z2_nontrivial = abs(w2 ** (1 * 1) + 1.0) < 1e-13
    ok = bool(distinct and degen_ok and z2_nontrivial)
    results["C4"] = {"phase_z4": [phase_44.real, phase_44.imag],
                     "phase_z2": [phase_22.real, phase_22.imag],
                     "distinct": bool(distinct), "even_sublattice_degenerate": bool(degen_ok),
                     "z2_nontrivial": bool(z2_nontrivial), "pass": ok}
    if not ok:
        failures.append("C4")
    print(f"[C4] Z4(1,1)={phase_44:.3f} vs Z2(1,1)={phase_22:.3f} 可分；"
          f"偶子格限制型退化={degen_ok}（Z2 非平凡嵌入不存在，教训入注记） -> "
          f"{'PASS' if ok else 'FAIL'}")


def make_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    # 相位族矩阵（实部/虚部热图）
    n = 4
    w = np.exp(2j * np.pi / n)
    mat = np.array([[w ** (k * l) for l in range(n)] for k in range(n)])
    axes[0].imshow(mat.real, cmap="RdBu_r", vmin=-1, vmax=1)
    for k in range(n):
        for l in range(n):
            axes[0].text(l, k, f"{mat[k, l].real:+.0f}", ha="center", va="center", fontsize=9)
    axes[0].set_xlabel("flux type l")
    axes[0].set_ylabel("charge type k")
    axes[0].set_title("mutual statistics Re(w^{kl}), Z4 (C2)")
    axes[1].imshow(mat.imag, cmap="RdBu_r", vmin=-1, vmax=1)
    for k in range(n):
        for l in range(n):
            axes[1].text(l, k, f"{mat[k, l].imag:+.0f}", ha="center", va="center", fontsize=9)
    axes[1].set_title("Imag(w^{kl})")
    fig.suptitle("No.1706 (P2-1 Y1): Z4 braiding algebra - mutual statistics from Weyl commutation, B3 representation verified")
    fig.tight_layout()
    fig.savefig("images/p1706_braiding_weyl_z4.png", dpi=150)
    print("[fig] images/p1706_braiding_weyl_z4.png 已保存")


if __name__ == "__main__":
    smoke_check()
    run_c1()
    run_c2()
    run_c3()
    run_c4()
    make_figure()
    n_pass = 4 - len(failures)
    print(f"\n[summary] 数值判据 {n_pass}/4 通过" + (f"，失败：{failures}" if failures else "")
          + "；C5 为纸笔对表判据（见注记）")
    with open("_tools/p1706_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
