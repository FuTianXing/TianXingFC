# -*- coding: utf-8 -*-
"""科普配图：针尖与雾——同一支指针的两半 + 圆上没有远近"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

# ---- 左面板：一支指针的两半 ----
ax = axes[0]
ax.set_xlim(-1.9, 2.3)
ax.set_ylim(-1.6, 1.7)
ax.set_aspect("equal")
ax.axis("off")
th = np.linspace(0, 2 * np.pi, 200)
ax.plot(np.cos(th), np.sin(th), color="#aaaaaa", lw=1.3, zorder=1)

# 雾：蒙在盘面上的灰色散点（模方份额的画像，围着指针方向浓、别处淡）
rng = np.random.default_rng(7)
theta_dir = np.deg2rad(55)
n = 420
ang = theta_dir + rng.normal(0, 0.85, n)
rad = 0.15 + rng.random(n) * 0.75
xs, ys = rad * np.cos(ang), rad * np.sin(ang)
inside = (xs**2 + ys**2) < 0.985
ax.scatter(xs[inside], ys[inside], s=7, color="#888888", alpha=0.35, zorder=2, linewidths=0)

# 指针
arr = FancyArrowPatch((0, 0), (np.cos(theta_dir), np.sin(theta_dir)),
                      arrowstyle="-|>", mutation_scale=22, color="#d95f02", lw=2.8, zorder=3)
ax.add_patch(arr)
# 角度弧
ax.add_patch(Arc((0, 0), 0.9, 0.9, theta1=0, theta2=55, color="#d95f02", lw=1.6, zorder=3))
ax.text(0.62, 0.20, r"$\theta$", color="#d95f02", fontsize=15, zorder=4)

ax.text(0, -1.42, "相位：指针的朝向，管往哪走", ha="center", fontsize=11.5, color="#333333")
ax.text(1.95, 1.28, "雾：振幅的模方\n管停在哪\n它就蒙在这张盘上", ha="center", fontsize=10.5, color="#555555")
ax.annotate("", xy=(1.08, 1.02), xytext=(1.55, 1.22),
            arrowprops=dict(arrowstyle="->", color="#888888", lw=1.1))
ax.set_title("同一支指针的两半", fontsize=13, pad=8)

# ---- 右面板：圆上没有远近 ----
ax2 = axes[1]
ax2.set_xlim(-1.1, 4.5)
ax2.set_ylim(-2.0, 1.7)
ax2.set_aspect("equal")
ax2.axis("off")

for cx, lab in ((0, "钟 A"), (3.4, "钟 B")):
    ax2.plot(cx + np.cos(th), np.sin(th), color="#aaaaaa", lw=1.3, zorder=1)
    d = np.deg2rad(40)
    a2 = FancyArrowPatch((cx, 0), (cx + np.cos(d), np.sin(d)),
                         arrowstyle="-|>", mutation_scale=16, color="#2c6fbb", lw=2.2, zorder=3)
    ax2.add_patch(a2)
    ax2.text(cx, -1.45, lab, ha="center", fontsize=11.5, color="#333333")

# 距离箭头
dist = FancyArrowPatch((0.35, 0.78), (3.05, 0.78), arrowstyle="<->",
                       mutation_scale=13, color="#666666", lw=1.3)
ax2.add_patch(dist)
ax2.text(1.7, 0.98, "相距任意远", ha="center", fontsize=11, color="#666666")
ax2.text(1.7, -0.62, "3 点到 4 点：都是同一段弧", ha="center", fontsize=11.5, color="#333333")
ax2.set_title("相位圆上没有远近", fontsize=13, pad=8)

fig.tight_layout()
fig.savefig("images/kepu_needle_fog_two_halves.png", dpi=160, facecolor="white")
print("saved")
