"""第三篇姊妹论文配图：信息的三册结构汇总（三面板）。
数据全部来自已入库判据：第 1185 号（容量册与熵亏册）、第 1188 号（三层比值）、
第 1194 号（负债通缩）。纯绘图脚本，无新判据。
输出：images/three_ledgers_paper3.png
"""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LN2 = math.log(2.0)

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

# ---- 面板一：册一（容量）与册二（熵亏），两档 ----
ax = axes[0]
tiers = ["today", "CMB"]
dSN = [219.1, 198.1]
dSD = [-73.0, -66.0]
x = np.arange(2)
ax.bar(x - 0.18, dSN, width=0.34, color="#2ca02c", label=r"$\Delta S_N$ (capacity)")
ax.bar(x + 0.18, dSD, width=0.34, color="#d62728", label=r"$\Delta S_D$ (cooling)")
for xi, v in zip(x - 0.18, dSN):
    ax.annotate(f"+{v:.0f}", (xi, v), textcoords="offset points", xytext=(0, 4),
                ha="center", fontsize=9)
for xi, v in zip(x + 0.18, dSD):
    ax.annotate(f"{v:.0f}", (xi, v), textcoords="offset points", xytext=(0, -14),
                ha="center", fontsize=9)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(["today tier", "CMB tier"])
ax.set_ylabel(r"$\Delta S$ [$k_B$ per DOF]")
ax.set_title("Ledger I vs. Ledger II (ratio 3.00)", fontsize=11)
ax.legend(fontsize=8)

# ---- 面板二：同一对涨落的三层比值 ----
ax = axes[1]
layers = ["disorder\n$2{:}1$", "energy\n$1{:}1$", "entropy\n$1.010{:}1$"]
vals = [2.0, 1.0, 1.0096]
colors = ["#4c72b0", "#dd8452", "#55a868"]
bars = ax.bar(range(3), vals, color=colors, alpha=0.85)
ax.axhline(1.0, color="k", ls="--", lw=1.0)
for i, v in enumerate(vals):
    ax.annotate(f"{v:g}", (i, v), textcoords="offset points", xytext=(0, 4),
                ha="center", fontsize=10)
ax.set_xticks(range(3))
ax.set_xticklabels(layers, fontsize=9)
ax.set_ylim(0, 2.4)
ax.set_ylabel("ratio (phase / amplitude)")
ax.set_title("One fluctuation pair, three ledgers", fontsize=11)

# ---- 面板三：册三（负债）通缩 ----
ax = axes[2]
S_REC = 219.1
D = np.logspace(-32, 0, 300)
ax.loglog(D, S_REC * D, lw=2, color="#1f77b4")
ax.axhline(1.0, color="crimson", ls="--", lw=1.2, label="budget per DOF ($E_P$)")
for name, dv, dx, dy in [("Planck", 1.0, -46, -14), ("quark", 1e-20, 8, -14), ("today", 1.9e-32, 8, 4)]:
    ax.scatter([dv], [S_REC * dv], s=32, color="darkorange", zorder=5)
    ax.annotate(f"{S_REC*dv:.1e}", (dv, S_REC * dv), textcoords="offset points",
                xytext=(dx, dy), fontsize=8)
ax.set_xlabel(r"disorder $D$")
ax.set_ylabel(r"erasure liability $L$ [$E_P$ per DOF]")
ax.set_title("Ledger III: sealed by deflation", fontsize=11)
ax.legend(fontsize=8, loc="lower right")

fig.tight_layout()
fig.savefig(r"D:\software\TianXingFC\images\three_ledgers_paper3.png", dpi=130)
print("图已存 images/three_ledgers_paper3.png")
