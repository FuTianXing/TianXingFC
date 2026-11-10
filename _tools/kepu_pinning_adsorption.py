# -*- coding: utf-8 -*-
"""科普配图：钉扎吸附的两块读数（深度随距离、脱钉门槛）。数据取自第 1458 与 1472 号注记。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [name]
        break
plt.rcParams["axes.unicode_minus"] = False

d = [10, 20, 40, 80, 120]
depth = [1.00, 0.41, 0.051, 0.013, 0.0073]
thr = [0.047, 0.075, 0.089, 0.145]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.9))

ax1.semilogy(d, depth, "o-", color="#1f4e79", lw=1.8, ms=6)
for x, y, t in zip(d, depth, ["100%", "41%", "5.1%", "1.3%", "0.73%"]):
    ax1.annotate(t, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9)
ax1.set_xlabel("台阶到缝的距离（格距）")
ax1.set_ylabel("吸附深度（归一化）")
ax1.set_title("(a) 越靠近缝，省的能量越多", fontsize=11)
ax1.set_xlim(0, 132)
ax1.set_ylim(4e-3, 2.0)
ax1.grid(True, which="both", ls=":", alpha=0.45)

bars = ax2.bar(range(4), thr, color="#a8442a", width=0.6)
labels = ["0.047", "0.075", "0.089", "0.145"]
for i, (b, t) in enumerate(zip(bars, labels)):
    ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, t,
             ha="center", fontsize=9)
ax2.set_xticks(range(4))
ax2.set_xticklabels(["组一", "组二", "组三", "组四"])
ax2.set_ylabel("脱钉门槛（力）")
ax2.set_title("(b) 四组参数下的脱钉门槛", fontsize=11)
ax2.set_ylim(0, 0.17)
ax2.grid(True, axis="y", ls=":", alpha=0.45)

fig.tight_layout()
fig.savefig("images/kepu_pinning_adsorption.png", dpi=170)
print("saved")
