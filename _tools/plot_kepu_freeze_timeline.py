# -*- coding: utf-8 -*-
"""科普配图：宇宙结冰时间线——混沌、锁相、格子铺开"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
th = np.linspace(0, 2 * np.pi, 60)
rng = np.random.default_rng(11)

def needle(ax, x, y, ang, color, r=0.55, lw=2.4):
    a = FancyArrowPatch((x - r * np.cos(ang) * 0.35, y - r * np.sin(ang) * 0.35),
                        (x + r * np.cos(ang), y + r * np.sin(ang)),
                        arrowstyle="-|>", mutation_scale=15, color=color, lw=lw, zorder=3)
    ax.add_patch(a)

# ---- 面板一：原初混沌 ----
ax = axes[0]
ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.7, 1.5)
ax.set_aspect("equal"); ax.axis("off")
pos = [(-0.55, 0.45), (0.5, 0.55), (-0.15, -0.5), (0.75, -0.35), (-0.95, -0.55)]
for (x, y) in pos:
    ax.add_patch(plt.Circle((x, y), 0.62, color="#cccccc", lw=1.1, fill=False, zorder=1))
    needle(ax, x, y, rng.uniform(0, 2 * np.pi), "#b05555")
ax.text(0, 1.25, "原初混沌", ha="center", fontsize=13)
ax.text(0, -1.45, "各自乱转，没有关联\n（无纠缠窗口）", ha="center", fontsize=10.5, color="#555555")

# ---- 面板二：锁相时刻 ----
ax = axes[1]
ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.7, 1.5)
ax.set_aspect("equal"); ax.axis("off")
for (x, y) in pos:
    ax.add_patch(plt.Circle((x, y), 0.62, color="#cccccc", lw=1.1, fill=False, zorder=1))
    needle(ax, x, y, np.deg2rad(35), "#d95f02", lw=2.8)
ax.text(0, 1.25, "锁相时刻", ha="center", fontsize=13)
ax.text(0, -1.45, "成核与结晶相变：\n全局绕数扇区一次选定", ha="center", fontsize=10.5, color="#555555")

# ---- 面板三：格子铺开 ----
ax = axes[2]
ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.7, 1.5)
ax.set_aspect("equal"); ax.axis("off")
gx = [(-1.0, 0.15), (0.0, 0.15), (1.0, 0.15)]
for x in (-1.5, -0.5, 0.5, 1.5):
    ax.plot([x, x], [-1.0, 0.75], color="#dddddd", lw=1.2, zorder=1)
for y in (-1.0, 0.75):
    ax.plot([-1.5, 1.5], [y, y], color="#dddddd", lw=1.2, zorder=1)
for (x, y) in gx:
    ax.add_patch(plt.Circle((x, y), 0.5, color="#cccccc", lw=1.1, fill=False, zorder=2))
    needle(ax, x, y, np.deg2rad(35), "#d95f02", r=0.5, lw=2.4)
a = FancyArrowPatch((-0.45, 0.42), (0.45, 0.42), arrowstyle="<->",
                    mutation_scale=11, color="#2c6fbb", lw=1.5, zorder=4)
ax.add_patch(a)
ax.text(0, 0.62, "关联维持", ha="center", fontsize=9.5, color="#2c6fbb")
ax.text(0, 1.25, "时空铺开", ha="center", fontsize=13)
ax.text(0, -1.45, "格子是那次齐步走的产物\n关联由结构维持，不再传递", ha="center", fontsize=10.5, color="#555555")

fig.tight_layout()
fig.savefig("images/kepu_freeze_lockin_timeline.png", dpi=160, facecolor="white")
print("saved")
