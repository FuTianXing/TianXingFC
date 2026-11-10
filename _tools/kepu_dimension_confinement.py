# -*- coding: utf-8 -*-
"""科普配图：二维宇宙里环值按面积衰减（左）、磁单极子从点变世界线（右）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Polygon, FancyArrowPatch

for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [name]
        break
plt.rcParams["axes.unicode_minus"] = False

areas = np.array([1, 4, 9])
data = {
    1.0: [0.4761, 0.0534, 0.0029],
    1.5: [0.6884, 0.2568, 0.0583],
    2.0: [0.8062, 0.4979, 0.2625],
}
colors = {1.0: "#1f4e79", 1.5: "#2f7d4f", 2.0: "#a8442a"}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))

for b, w in data.items():
    lnw = np.log(w)
    ax1.plot(areas, lnw, "o-", color=colors[b], lw=1.6, ms=5,
             label=r"$\beta=%.1f$，$\sigma=%.3f$" % (b, -np.polyfit(areas, lnw, 1)[0]))
ax1.set_xlabel("回路围住的面积（格）")
ax1.set_ylabel("ln 环值")
ax1.set_title("(a) 两个空间维：按面积直线下降", fontsize=11)
ax1.legend(fontsize=8, loc="lower left")
ax1.grid(True, ls=":", alpha=0.45)

ax2.set_xlim(0, 10)
ax2.set_ylim(0, 6)
ax2.axis("off")

plane1 = Polygon([[0.4, 1.4], [3.0, 2.0], [4.4, 1.2], [1.8, 0.6]],
                 closed=True, facecolor="#dce6f1", edgecolor="#1f4e79", lw=1.2)
ax2.add_patch(plane1)
ax2.plot([2.4], [1.3], "o", color="#a8442a", ms=9)
ax2.text(2.4, 0.15, "2+1 维：点状涨落", ha="center", fontsize=9)
ax2.text(2.4, 2.5, "禁闭", ha="center", fontsize=9, color="#a8442a")

plane2 = Polygon([[5.6, 1.4], [8.2, 2.0], [9.6, 1.2], [7.0, 0.6]],
                 closed=True, facecolor="#dce6f1", edgecolor="#1f4e79", lw=1.2)
ax2.add_patch(plane2)
ax2.plot([7.6, 7.6], [0.2, 3.4], color="#2f7d4f", lw=2.2)
ax2.plot([7.6], [1.3], "o", color="#2f7d4f", ms=6)
ax2.text(7.6, 0.0, "3+1 维：世界线", ha="center", fontsize=9)
ax2.text(7.6, 3.6, "去禁闭", ha="center", fontsize=9, color="#2f7d4f")
ax2.annotate("时间方向", xy=(7.72, 3.2), xytext=(8.3, 3.6), fontsize=8,
             arrowprops=dict(arrowstyle="->", lw=0.9, color="#2f7d4f"))
ax2.set_title("(b) 换维度：涨落的形状换了", fontsize=11)

fig.tight_layout()
fig.savefig("images/kepu_dimension_confinement.png", dpi=170)
print("saved")
