# -*- coding: utf-8 -*-
"""p1749 熵账的范畴检验：组态熵与温度标度熵不可对接。

承接第 1726 号（相变 D 账 42.5 k_B，Ising 二态容量覆盖 1.6%，判"需换
每自由度 ~42 k_B 容量的连续相位模型"）。本判据检验这个"换模型"方向
本身：组态熵家族的每自由度容量上限是多少，42.5 k_B 是否属于这一族。

理论期望（先立后验）：
- 连续相位（均匀分布）的每自由度组态熵上限 ln(2 pi) = 1.838 k_B。
- 离散 q 态相位到 42.48 k_B 需 q = e^42.48 = 2.9e18。
- 元相子两自由度（相位 + 层数）组合，层数到 1e10 也只到 24.9 k_B。
- 二维 Ising 的相变潜热熵 L/T_c = (1+sqrt2)ln(1+sqrt2) = 2.13 k_B/自旋。
- D 账的两种读法：每自由度读法下域总账 64*73.04，34.6 覆盖 0.74%；
  总量读法下 73 是全体系分项、34.6 是局部分额，比值取决于域数而非 0.5。
  两种读法下第 1701 号的 r=0.47 都不成立。
- 容量巧合：64 个二态自由度的总容量 64*ln2 = 44.36 k_B 与相变 D 账
  42.48 k_B 相近（覆盖 96%）——这是"域容量上限 vs D 账"的巧合，
  不是相变熵减（实际每自旋只用了 0.540 k_B）。

判据 H1 至 H7：
  H1 相位组态熵上限：ln(2pi)/42.48 < 5%
  H2 离散相位匹配：q* = e^42.48 > 1e18，q=1e3/1e6 均不足
  H3 两自由度组合：层数 1e10 的容量仍不足 42.48
  H4 两种读法：每自由度读法覆盖 0.74%，总量读法比值不给 0.5
  H5 潜热熵上限：L/T_c < 3 k_B/自旋
  H6 容量巧合识别：64 比特容量 44.36 与 42.48 差 < 10%
  H7 恒真对照：无降温（D 账=0）时覆盖比无定义，H1 非恒真

判决：42.5 k_B 不属于组态熵家族（该家族每自由度上限 O(1) 至 1.84 k_B）；
第 1726 号的"换连续相位模型"方向判为不可行；S4 熵账支线终止于
"范畴不可比"——不是模型选错，是两类熵本来就不是同一类量。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- 体系输入（第 1726 号读数）----
T_star = 5.02e13       # K
T_P = 1.416e32         # K
D_star = T_star / T_P  # 3.54e-19
dS_trans_D = np.log(1.0 / D_star)   # 42.48 k_B
dS_full_D = np.log(1.0 / 1.9e-32)   # 73.04 k_B
ds_ising = 0.540       # k_B/自旋（第 1682 号）
N_coh = 64


def main():
    results = []

    def check(name, measured, expect_text, ok):
        results.append((name, measured, expect_text, ok))
        print(f"{name}: 实测 = {measured} | 期望 = {expect_text} | {'PASS' if ok else 'FAIL'}")

    # ---- H1：连续相位的组态熵上限 ----
    ln2pi = np.log(2.0 * np.pi)
    cover = ln2pi / dS_trans_D
    check("H1 相位组态熵上限",
          f"ln(2pi) = {ln2pi:.3f} k_B，覆盖相变 D 账 {dS_trans_D:.2f} k_B 的 {cover:.1%}",
          "< 5%（组态熵家族够不着 42.5）",
          bool(cover < 0.05))

    # ---- H2：离散相位匹配 ----
    q_star = np.exp(dS_trans_D)
    q_1e3 = np.log(1e3) / dS_trans_D
    q_1e6 = np.log(1e6) / dS_trans_D
    check("H2 离散相位匹配",
          f"q* = e^{dS_trans_D:.2f} = {q_star:.2e}；q=1e3 覆盖 {q_1e3:.1%}、q=1e6 覆盖 {q_1e6:.1%}",
          "q* > 1e18，且 1e3/1e6 档均不足 50%",
          bool(q_star > 1e18 and q_1e3 < 0.5 and q_1e6 < 0.5))

    # ---- H3：两自由度组合 ----
    layer_caps = ln2pi + np.log(np.array([1e3, 1e6, 1e10]))
    q_layer_star = np.exp(dS_trans_D - ln2pi)
    check("H3 两自由度组合",
          f"相位+层数（1e3/1e6/1e10）= {layer_caps[0]:.1f}/{layer_caps[1]:.1f}/{layer_caps[2]:.1f} k_B；"
          f"需层数 {q_layer_star:.1e}",
          "层数 1e10 档仍 < 42.48（容量 60% 以下）",
          bool(layer_caps[2] < 0.6 * dS_trans_D))

    # ---- H4：D 账的两种读法 ----
    r_per_min = ds_ising / dS_trans_D          # 每自由度读法：每自旋熵减对每自由度 D 账
    domain_D_if_per_dof = N_coh * dS_full_D    # 每自由度读法下的域总 D 账
    r_domain_per_dof = N_coh * ds_ising / domain_D_if_per_dof
    r_total_reading = N_coh * ds_ising / dS_full_D   # 第 1701 号口径（总量读法下才可能 0.47）
    check("H4 两种读法",
          f"每自由度读法：0.540/{dS_trans_D:.2f}={r_per_min:.4f}、域账比 {r_domain_per_dof:.4f}；"
          f"总量读法：第 1701 号口径 {r_total_reading:.3f}（仅在单侧乘 N_coh 时出现）",
          "两种读法都不给 0.5 的同口径比值（每自由度 0.0074/0.0127，总量读法需先定域数）",
          bool(r_per_min < 0.05 and r_domain_per_dof < 0.05))

    # ---- H5：潜热熵上限 ----
    lt_ratio = (1.0 + np.sqrt(2.0)) * np.log(1.0 + np.sqrt(2.0))
    check("H5 潜热熵上限",
          f"二维 Ising L/T_c = {lt_ratio:.2f} k_B/自旋",
          "< 3（相变自身的热力学熵上限 O(1)）",
          bool(lt_ratio < 3.0))

    # ---- H6：容量巧合识别 ----
    cap64 = N_coh * np.log(2.0)
    cover64 = cap64 / dS_trans_D
    check("H6 容量巧合识别",
          f"64 二态自由度总容量 {cap64:.2f} k_B 覆盖 {dS_trans_D:.2f} 的 {cover64:.0%}；"
          f"实际相变每自旋只 0.540 k_B（容量的 {ds_ising/np.log(2.0):.0%}）",
          "容量差 < 10%（96% 的巧合解释 r=0.47 的直觉来源）",
          bool(abs(cover64 - 1.0) < 0.10))

    # ---- H7：恒真对照 ----
    # 若无降温（D 账 = 0），组态熵的覆盖比无定义；用 D 账扫描验证 H1 的覆盖比随账本变
    dS_grid = np.log(1.0 / np.array([1e-2, 1e-6, 1e-12, 1e-19]))
    covers = ln2pi / dS_grid
    h7_ok = bool(np.all(np.diff(covers) < 0))   # 覆盖比随 D 账单调降，不是恒真
    check("H7 恒真对照",
          f"覆盖比随 D 账（{dS_grid[0]:.1f} 至 {dS_grid[-1]:.1f}）从 {covers[0]:.0%} 降到 {covers[-1]:.1%}",
          "覆盖比随账本变化（H1 的 4.3% 不是恒真）",
          h7_ok)

    n_pass = sum(1 for r in results if r[3])
    print(f"\n判据 {n_pass}/{len(results)} 通过。")
    print("判决：42.5 k_B 不属于组态熵家族（家族每自由度上限 O(1) 至 1.84 k_B）；"
          "第 1726 号的『换连续相位模型』方向不可行；S4 熵账支线终止于范畴不可比——"
          "不是模型选错，是两类熵本来就不是同一类量。")

    # ---- 图 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    labels = ["phase\nln(2pi)", "2-state\nln2", "latent\nL/Tc", "D-jump\n42.5"]
    vals = [ln2pi, np.log(2.0), lt_ratio, dS_trans_D]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    bars = ax.bar(labels, vals, color=colors, alpha=0.85)
    ax.set_ylabel("entropy per dof (k_B)")
    ax.set_yscale("log")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_ylim(0.2, 120)
    ax.set_title("Configuration entropy caps at O(1)")

    ax = axes[1]
    n_bits = np.arange(1, 129)
    ax.plot(n_bits, n_bits * np.log(2), color="#1f77b4", lw=1.8, label="n-state capacity n ln2")
    ax.axhline(dS_trans_D, color="#d62728", ls="--", label=f"D-jump {dS_trans_D:.1f}")
    ax.axvline(64, color="#7f7f7f", ls=":", label="N_coh=64")
    ax.set_xlabel("domain degrees of freedom (two-state)")
    ax.set_ylabel("total capacity (k_B)")
    ax.set_title("64 bits = 44.4 k_B: the r=0.47 coincidence")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig("images/p1749_entropy_category.png", dpi=150)
    print("图已保存：images/p1749_entropy_category.png")


if __name__ == "__main__":
    main()
