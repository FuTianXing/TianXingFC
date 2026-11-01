"""P4-66 科目三（第 1188 号）：CMB 双分量无序度比 2:1 的熵换算与光子熵预算对接。

理论期望（M3 判据设计，温度论文统计层口径）：
- K-1（双分量熵贡献比）：运动学定理 1-ξ = 2(1-η) 给无序度比 2:1；对数熵
  S = C' + ln(1-η)（系数 1/2 + 1/2 能量均分）把无序度比压缩为熵贡献近均分。
  判据：熵贡献比 ln(1-η0)/ln(1-ξ0) ∈ [0.9, 1.1]（容差从对数曲率误差预算推）。
- K-2（熵亏交叉核对）：每元相子相对最大熵端（普朗克端）的熵亏
  = |ln(1-η0)|/2 + |ln(1-ξ0)|/2，与第 1185 号 ΔS_D = 73.0 k_B 一致（差 < 1%）。
- K-3（光子熵预算对接）：体系容量记录（N 增长 +219 k_B/自由度，N ≥ N_γ）
  覆盖标准 CMB 光子熵 ~3.6e88 k_B，量级相容无矛盾（覆盖比 ≥ 10 倍）。

边界声明：量级核对与结构换算，不自造熵公式；统计力学输入按熵词条与
温度论文口径沿用；不检验波粒耦合弛豫动力学（D7 失衡方向归弛豫线）。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

results = []

def check(name, measured, expect_text, ok):
    results.append((name, measured, expect_text, ok))
    print(f"{name}: 实测 = {measured} | 期望 = {expect_text} | {'PASS' if ok else 'FAIL'}")

# ---- 体系输入（温度论文与第 1185 号口径，无新常数）----
D_eta = 1.9e-32     # 1-η_0（相位侧无序度，今天）
D_xi = 2 * D_eta    # 运动学定理：1-ξ = 2(1-η)（幅度侧无序度）
dS_D_1185 = 73.0    # 第 1185 号 ΔS_D（k_B/自由度）
S_gamma_std = 3.6e88  # 标准 CMB 光子熵（k_B，可观测宇宙）

# ---- K-1：双分量熵贡献比（对数换算）----
s_phase = np.log(D_eta)     # 相位侧对数项（负值）
s_amp = np.log(D_xi)        # 幅度侧对数项
ratio_entropy = s_phase / s_amp
check("K-1 双分量熵贡献比",
      f"ln(1-η0)={s_phase:.2f}, ln(1-ξ0)={s_amp:.2f}, 比值={ratio_entropy:.4f}",
      "∈ [0.9, 1.1]（无序度 2:1 经对数压缩为熵贡献近均分）",
      0.9 <= ratio_entropy <= 1.1)
print("    结构读数：无序度比 2:1（运动学层），能量贡献 1:1（均分），"
      f"熵贡献 {ratio_entropy:.3f}:1（对数压缩）——三层比值各自成立，互不混算。")

# ---- K-2：熵亏交叉核对（与第 1185 号）----
deficit = (abs(s_phase) + abs(s_amp)) / 2.0
rel = abs(deficit - dS_D_1185) / dS_D_1185
check("K-2 熵亏交叉核对",
      f"每自由度熵亏={deficit:.1f} k_B（第 1185 号 ΔS_D={dS_D_1185:.1f}），相对差={rel:.4%}",
      "相对差 < 1%", rel < 0.01)

# ---- K-3：光子熵预算对接（量级相容）----
N_gamma = 1e89                       # 可观测宇宙 CMB 光子数（标准宇宙学）
coverage = (219.0 * N_gamma) / S_gamma_std
check("K-3 光子熵预算对接",
      f"容量记录增长 {219.0:.0f} k_B/自由度 × N(≥{N_gamma:.0e})，"
      f"对标准光子熵 {S_gamma_std:.1e} k_B 覆盖比={coverage:.1e}",
      "量级相容：覆盖比 ≥ 10（容量记录无矛盾）", coverage >= 10.0)
print("    对接读数：CMB 光子熵是容量记录的一小部分；熵亏记录（K-2）由容量记录（K-3）兜住，"
      "与第 1185 号候选乙自洽。")

# ---- 汇总 ----
n_pass = sum(1 for r in results if r[3])
print(f"\n判据 {n_pass}/{len(results)} 通过。")
print("M3 交付：双分量熵换算完成（无序度 2:1、能量 1:1、熵贡献近 1:1 三层各自成立），"
      "熵亏记录与容量记录交叉自洽。M4 就绪：P8c 关闭裁决提请作者。")

# ---- 图：三层比值与熵亏记录 ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
kinds = ["disorder ratio", "energy ratio", "entropy ratio"]
vals = [2.0, 1.0, ratio_entropy]
ax.bar(kinds, vals, color=["#d62728", "#1f77b4", "#2ca02c"])
ax.axhline(1.0, ls=":", c="gray")
ax.set_ylabel("ratio (phase : amplitude)")
ax.set_title("D7 two-component ratios (today)")
ax = axes[1]
kinds2 = ["entropy deficit\n(this work)", "1185 dS_D\n(cross-check)"]
vals2 = [deficit, dS_D_1185]
ax.bar(kinds2, vals2, color=["#2ca02c", "#1f77b4"])
ax.set_ylabel("k_B per onphasor")
ax.set_title("K-2: entropy deficit cross-check")
fig.tight_layout()
fig.savefig(r"D:\software\TianXingFC\images\cmb_entropy_1188.png", dpi=130)
print("图已存 images/cmb_entropy_1188.png")
