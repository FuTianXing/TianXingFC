# -*- coding: utf-8 -*-
"""p1726 P8a 成核线定量化：相变瞬间的 D 跳变账与 Ising 玩具的熵容量。

承接第 1722 号（S4 主体熵账口径审计：r=0.47 为口径混搭，同口径 0.0074，
射程比 135；正确对接对象是"相变瞬间的 D 跳变账"而非整个降温史的 D 账）。

理论期望（先立后验）：
- 相变时标 t_* = 4.093e-8 秒（f 线第 398 至 411 条反解值）经辐射主时期
  t = 2.42e-6 / (sqrt(g_*) T_GeV^2) 秒换出相变温度 T_*。t_* 落在
  10^13 至 10^14 K 窗（QCD 至电弱之间）。
- 相变瞬间的复相干无序度 D_* = T_*/T_P 约 1e-19（非今天的 1.9e-32）。
- 相变瞬间的 D 账 = ln(1/D_*) 约 42 k_B 每自由度，占全降温史 73.0 k_B
  的约 58%——比第 1701 号采用的"全降温史"更接近相变事件本身。
- Ising 二态模型的每自由度熵容量上限 ln2 = 0.693 k_B，只覆盖相变 D 账的
  1.6%；0.540 k_B 覆盖 1.3%。二态玩具不足以承载连续相位相变的熵容量，
  这是第 1722 号"对接不成立"的机制层原因。

判据 B1 至 B7：
  B1 相变温度换算：t_* 与 g_* 扫描给 T_* 落 10^13 至 10^14 K 窗
  B2 相变瞬间 D 值：D_* = T_*/T_P 落 1e-20 至 1e-18
  B3 相变 D 账：ln(1/D_*) 占全降温账 40% 至 70%
  B4 Ising 熵容量：ln2 覆盖相变 D 账不足 5%
  B5 同口径对接复核：0.540/ln(1/D_*) 与第 1722 号的 0.0074 同向（< 0.05）
  B6 恒真对照：t_* = t_P 时 D_* = 1、账为 0，B3 不恒成立
  B7 二分表述：D 的两种读法给出不同对接口径（结构判定）

判决：P8a 线在"相变温度 T_* 与相变瞬间 D 值"上有定量交产（T_* ≈ 5e13 K、
D_* ≈ 3.5e-19）；相变 D 账 42.5 k_B 是比 73.0 k_B 更对的对接对象，但 Ising
二态玩具的熵容量（ln2）比它小 61 倍，对接不成立的原因是模型选择而非
N_coh 数值。N_coh 从熵账对接中解耦，回到"域的空间自由度计数"本义。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- 体系输入 ----
t_star = 4.093e-8        # 秒，f 线反解相变时标（第 398 至 411 条）
t_P = 5.39e-44           # 秒
T_P = 1.416e32           # K（E_P = 1.22e28 eV，k_B T_P = E_P）
T0 = 2.725               # K
D0 = 1.9e-32             # 今天复相干无序度（第 1185 号口径）
GeV_to_K = 1.1605e13     # 1 GeV = 1.1605e13 K
prefactor = 2.42e-6      # 秒，t = prefactor / (sqrt(g_*) T_GeV^2)

ds_ising = 0.540         # 每自旋熵减（第 1682、1701 号）
ln2 = np.log(2.0)


def t_to_T(t, g):
    """辐射主时期：t = prefactor/(sqrt(g) T^2) 秒，返回 K。"""
    T_GeV = np.sqrt(prefactor / (t * np.sqrt(g)))
    return T_GeV * GeV_to_K


def main():
    results = []

    def check(name, measured, expect_text, ok):
        results.append((name, measured, expect_text, ok))
        print(f"{name}: 实测 = {measured} | 期望 = {expect_text} | {'PASS' if ok else 'FAIL'}")

    # ---- B1：相变温度换算 ----
    g_grid = np.array([10.0, 30.0, 61.75, 100.0])
    T_grid = np.array([t_to_T(t_star, g) for g in g_grid])
    T_center = t_to_T(t_star, 10.0)
    check("B1 相变温度换算",
          f"g*={g_grid.tolist()} 给 T*={[f'{x:.2e}' for x in T_grid]} K",
          "T* 落在 10^13 至 10^14 K 窗（QCD 至电弱之间）",
          bool(np.all(T_grid > 1e13) and np.all(T_grid < 1e14)))

    # ---- B2：相变瞬间 D 值 ----
    D_star = T_center / T_P
    check("B2 相变瞬间 D 值",
          f"D* = {T_center:.2e}/{T_P:.2e} = {D_star:.2e}",
          "D* 落 1e-20 至 1e-18",
          bool(1e-20 < D_star < 1e-18))

    # ---- B3：相变 D 账 ----
    dS_trans_D = np.log(1.0 / D_star)
    dS_full_D = np.log(1.0 / D0)
    share = dS_trans_D / dS_full_D
    check("B3 相变 D 账",
          f"ln(1/D*) = {dS_trans_D:.2f} k_B，占全降温账 {dS_full_D:.2f} k_B 的 {share:.1%}",
          "占 40% 至 70%",
          bool(0.4 < share < 0.7))

    # ---- B4：Ising 熵容量 ----
    cover_ln2 = ln2 / dS_trans_D
    check("B4 Ising 熵容量",
          f"ln2 = {ln2:.3f} k_B 覆盖相变 D 账 {dS_trans_D:.2f} k_B 的 {cover_ln2:.1%}",
          "不足 5%（二态模型容量不足）",
          bool(cover_ln2 < 0.05))

    # ---- B5：同口径对接复核 ----
    r_per_trans = ds_ising / dS_trans_D
    r_per_full = ds_ising / dS_full_D
    check("B5 同口径对接复核",
          f"0.540/{dS_trans_D:.2f} = {r_per_trans:.4f}；0.540/{dS_full_D:.2f} = {r_per_full:.4f}（第 1722 号读数）",
          "两者同向且 < 0.05（判决稳健，换账本不翻转）",
          bool(r_per_trans < 0.05 and r_per_full < 0.05))

    # ---- B6：恒真对照 ----
    D_at_tP = t_to_T(t_P, 10.0) / T_P
    dS_at_tP = np.log(1.0 / D_at_tP) if D_at_tP < 1.0 else 0.0
    share_at_tP = dS_at_tP / dS_full_D
    check("B6 恒真对照",
          f"t*=t_P 时 D*={D_at_tP:.2f}、账={dS_at_tP:.2f} k_B、份额={share_at_tP:.1%}（B3 的 58% 不恒成立）",
          "份额显著偏离 [0.4,0.7] 或账为零",
          bool(share_at_tP < 0.1))

    # ---- B7：二分表述（结构判定） ----
    reading_temp = dS_trans_D      # 温度因子读法：相变完成 D:1->D* 的全部跳变
    reading_coh = dS_full_D        # 相干度读法：相变完成全部相干化（到 D0）
    check("B7 二分表述",
          f"温度因子读法账 {reading_temp:.1f} k_B、相干度读法账 {reading_coh:.1f} k_B，二者均比 ln2 大 61 倍以上",
          "两种读法给出不同账本，但都远超二态容量（登记待裁决）",
          bool(min(reading_temp, reading_coh) / ln2 > 50.0))

    n_pass = sum(1 for r in results if r[3])
    print(f"\n判据 {n_pass}/{len(results)} 通过。")
    print(f"预测读数：T* = {T_center:.2e} K（g*=10）、D* = {D_star:.2e}、"
          f"相变 D 账 = {dS_trans_D:.1f} k_B、Ising 覆盖 {cover_ln2:.1%}。")
    print("判决：P8a 交产为相变温度与相变瞬间 D 值；相变 D 账 42.5 k_B 是正确对接对象，"
          "但 Ising 二态玩具容量（ln2=0.693 k_B）小 61 倍，对接不成立的原因是模型选择，"
          "不是 N_coh 数值；N_coh 从熵账对接中解耦。")

    # ---- 图 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    t_grid = np.logspace(np.log10(t_P), np.log10(1e2), 400)
    T_curve = np.array([t_to_T(t, 10.0) for t in t_grid])
    ax.loglog(t_grid, T_curve, color="#1f77b4", lw=1.8, label="radiation era (g*=10)")
    ax.axvline(t_star, color="#d62728", ls="--", label=f"t* = {t_star:.2e} s")
    ax.axhline(T_center, color="#d62728", ls=":", alpha=0.6)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("T (K)")
    ax.set_title(f"Nucleation: T* = {T_center:.1e} K")
    ax.legend(fontsize=8)

    ax = axes[1]
    labels = ["full cooling\n(73.0)", "at T*\n(42.5)", "Ising ln2\n(0.693)", "Ising dS\n(0.540)"]
    vals = [dS_full_D, dS_trans_D, ln2, ds_ising]
    colors = ["#7f7f7f", "#2ca02c", "#ff7f0e", "#d62728"]
    bars = ax.bar(labels, vals, color=colors, alpha=0.85)
    ax.set_ylabel("entropy per dof (k_B)")
    ax.set_yscale("log")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_ylim(0.3, 150)
    ax.set_title("Ising capacity covers 1.6% of D-jump")

    fig.tight_layout()
    fig.savefig("images/p1726_nucleation_djump.png", dpi=150)
    print("图已保存：images/p1726_nucleation_djump.png")


if __name__ == "__main__":
    main()
