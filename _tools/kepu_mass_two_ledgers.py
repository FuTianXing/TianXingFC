# -*- coding: utf-8 -*-
"""科普配图：质量从哪来——一根弹簧的两次转岗（两套账对照四面板）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False

C_SPRING = "#c8781e"   # 弹簧橙
C_MASS = "#2b6cb0"     # 旧账质量蓝
C_LIGHT = "#d9a520"    # 光黄
C_BG = "#7a9e7e"       # 背景点阵绿
C_PART = "#8b3a62"     # 咬合粒子紫红
C_DIM = "#b8b8b8"      # 浅咬合灰

fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2))
fig.patch.set_facecolor("#faf7f0")

def draw_spring(ax, x0, y0, x1, y1, n=9, color=C_SPRING, lw=2.4):
    t = np.linspace(0, 1, 240)
    xs = x0 + (x1 - x0) * t
    ys = y0 + (y1 - y0) * t
    wob = 0.16 * np.sin(2 * np.pi * n * t)
    dx, dy = x1 - x0, y1 - y0
    L = np.hypot(dx, dy)
    nx, ny = -dy / L, dx / L
    ax.plot(xs + wob * nx, ys + wob * ny, color=color, lw=lw, zorder=3)

# 面板 A：旧账——弹簧按珠子
ax = axes[0][0]
ax.set_facecolor("#ffffff")
draw_spring(ax, 0.5, 1.0, 0.5, 0.52)
ax.add_patch(plt.Circle((0.5, 0.44), 0.13, color=C_MASS, zorder=4))
ax.annotate("", xy=(0.5, 0.60), xytext=(0.5, 0.80),
            arrowprops=dict(arrowstyle="-|>", color="#444444", lw=2.2))
ax.text(0.56, 0.70, "按住它\n要花力气", fontsize=11, color="#444444")
ax.text(0.5, 0.16, "旧账：按得越紧越重", ha="center", fontsize=13, weight="bold")
ax.text(0.5, 0.045, "轻重的来源＝锁定弹簧（被按住的花费）", ha="center", fontsize=10, color="#666666")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("A  旧账：一根弹簧管轻重", fontsize=13.5, pad=8)

# 面板 B：转岗——弹簧专职管光
ax = axes[0][1]
ax.set_facecolor("#ffffff")
draw_spring(ax, 0.22, 0.86, 0.22, 0.42)
ax.text(0.22, 0.22, "弹簧转岗", ha="center", fontsize=11.5, color=C_SPRING, weight="bold")
t = np.linspace(0, 1, 300)
xw = 0.55 + 0.34 * t
yw = 0.64 + 0.10 * np.sin(2 * np.pi * 3.2 * t)
ax.plot(xw, yw, color=C_LIGHT, lw=2.6, zorder=3)
xw2 = 0.55 + 0.34 * t
yw2 = 0.30 + 0.045 * np.sin(2 * np.pi * 7.5 * t)
ax.plot(xw2, yw2, color=C_LIGHT, lw=2.6, alpha=0.85, zorder=3)
ax.text(0.72, 0.775, "真空里：快", fontsize=10.5, color="#8a6d1a")
ax.text(0.72, 0.20, "玻璃里：慢", fontsize=10.5, color="#8a6d1a")
ax.text(0.5, 0.16, "转岗：专管光的快慢", ha="center", fontsize=13, weight="bold")
ax.text(0.5, 0.045, "轻重这份工，弹簧不再兼任", ha="center", fontsize=10, color="#666666")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("B  转岗：同一根弹簧专职管光", fontsize=13.5, pad=8)

# 面板 C：新账——人群咬合
ax = axes[1][0]
ax.set_facecolor("#ffffff")
rng = np.random.default_rng(7)
gx, gy = np.meshgrid(np.linspace(0.08, 0.92, 9), np.linspace(0.30, 0.92, 6))
ax.scatter(gx, gy, s=46, color=C_BG, alpha=0.55, zorder=2)
for r, a in [(0.30, 0.16), (0.20, 0.28), (0.12, 0.42)]:
    ax.add_patch(plt.Circle((0.5, 0.60), r, color=C_PART, alpha=a, zorder=3))
ax.add_patch(plt.Circle((0.5, 0.60), 0.075, color=C_PART, zorder=4))
ax.annotate("咬合越深", xy=(0.62, 0.72), xytext=(0.78, 0.88),
            fontsize=10.5, color=C_PART,
            arrowprops=dict(arrowstyle="-|>", color=C_PART, lw=1.6))
ax.text(0.5, 0.16, "新账：陷得越深越重", ha="center", fontsize=13, weight="bold")
ax.text(0.5, 0.045, "轻重的来源＝与均匀背景的咬合深度", ha="center", fontsize=10, color="#666666")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("C  新账：背景咬合定轻重", fontsize=13.5, pad=8)

# 面板 D：红利——重而不亮
ax = axes[1][1]
ax.set_facecolor("#ffffff")
ax.scatter(gx, gy, s=46, color=C_BG, alpha=0.55, zorder=2)
for r, a in [(0.26, 0.16), (0.17, 0.28), (0.10, 0.42)]:
    ax.add_patch(plt.Circle((0.32, 0.62), r, color=C_PART, alpha=a, zorder=3))
ax.add_patch(plt.Circle((0.32, 0.62), 0.065, color=C_PART, zorder=4))
ax.add_patch(plt.Circle((0.70, 0.56), 0.085, facecolor="#ffffff",
                        edgecolor=C_DIM, lw=2.2, linestyle="--", zorder=4))
ax.text(0.70, 0.56, "?", ha="center", va="center", fontsize=15, color="#888888", zorder=5)
ax.text(0.32, 0.36, "普通粒子\n（深咬合·有脾气）", ha="center", fontsize=10, color=C_PART)
ax.text(0.70, 0.36, "浅咬合态\n（重而不亮）", ha="center", fontsize=10, color="#777777")
ax.text(0.5, 0.16, "红利：重而不亮的粒子有了住址", ha="center", fontsize=13, weight="bold")
ax.text(0.5, 0.045, "不发光、不挡光、只留引力——暗物质候选挂上主位", ha="center", fontsize=10, color="#666666")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("D  红利：安静的家伙有了名分", fontsize=13.5, pad=8)

fig.suptitle("质量的两套账：弹簧按珠子（旧）与背景咬合（新）", fontsize=16, y=0.985)
fig.tight_layout(rect=(0, 0, 1, 0.96))
out = "images/kepu_mass_two_ledgers.png"
fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
print("saved:", out)
