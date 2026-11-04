# -*- coding: utf-8 -*-
"""元相子几何结构示意图（对外发布版 §2.1 配图）。输出 images/phaseon_geometry.png。"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "images", "phaseon_geometry.png")

fig, axes = plt.subplots(2, 2, figsize=(10.6, 10.0))
for ax in axes.ravel():
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)

# ---------------- (a) 相位圆 ----------------
ax = axes[0, 0]
t = np.linspace(0, 2 * np.pi, 400)
ax.plot(np.cos(t), np.sin(t), color="black", lw=1.8)
ax.axhline(0, color="0.75", lw=0.7, ls=":")
ax.axvline(0, color="0.75", lw=0.7, ls=":")

ang = np.deg2rad(52)
ax.annotate("", xy=(np.cos(ang), np.sin(ang)), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color="#1f4e9c", lw=2.0))
arc = np.linspace(0, ang, 80)
ax.plot(0.32 * np.cos(arc), 0.32 * np.sin(arc), color="#1f4e9c", lw=1.4)
ax.text(0.43, 0.25, r"$\theta_k$", color="#1f4e9c", fontsize=15)
ax.text(-0.60, 0.50, r"$\psi_k=e^{i\theta_k}$", fontsize=13.5)

arc2 = np.linspace(np.deg2rad(150), np.deg2rad(395), 200)
ax.plot(1.22 * np.cos(arc2), 1.22 * np.sin(arc2), color="#c0392b", lw=1.6)
ax.annotate("", xy=(1.22 * np.cos(arc2[-1]), 1.22 * np.sin(arc2[-1])),
            xytext=(1.22 * np.cos(arc2[-6]), 1.22 * np.sin(arc2[-6])),
            arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=1.6))
ax.text(0.0, 1.40, r"整周 $=2\pi$ 闭合", color="#c0392b", fontsize=11, ha="center")

ax.annotate("", xy=(0, 0.72), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color="#2e7d32", lw=1.8, ls="--"))
ax.text(0.08, 0.62, "法向", color="#2e7d32", fontsize=11)
ax.text(0.0, -1.24, "半径对应作用量量子", fontsize=11.5, ha="center")
ax.set_title("(a) 元相子 = 单位圆上的相位", fontsize=13)

# ---------------- (b) 闭合生成像素与节拍 ----------------
ax = axes[0, 1]
xs = np.arange(-1.2, 1.21, 0.6)
for x in xs:
    ax.plot([x], [0.30], marker="o", ms=11, mfc="white", mec="black", mew=1.6)
for x0, x1 in zip(xs[:-1], xs[1:]):
    ax.annotate("", xy=(x1 - 0.12, 0.30), xytext=(x0 + 0.12, 0.30),
                arrowprops=dict(arrowstyle="<|-|>", color="#1f4e9c", lw=1.3))
ax.text(0.0, 0.47, r"$l_P$", color="#1f4e9c", fontsize=14, ha="center")
ax.annotate("", xy=(1.30, 0.95), xytext=(-1.30, 0.95),
            arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=1.6))
ax.text(0.0, 1.05, r"每拍 $t_P$ 前进一格", color="#c0392b", fontsize=11.5, ha="center")
ax.text(0.0, -0.30, "闭合一次 → 一个像素", fontsize=11.5, ha="center")
ax.text(0.0, -0.68, r"$c=l_P/t_P$", fontsize=15, ha="center")
ax.text(0.0, -1.08, "空间 = 闭合事件的累积\n时间 = 闭合事件的计数",
        fontsize=11, ha="center", va="top")
ax.set_title("(b) 满周闭合生成像素与节拍", fontsize=13)


# ---------------- (c) 倾角与满偏 ----------------
def ellipse(ax, center, a, b, rot, **kw):
    tt = np.linspace(0, 2 * np.pi, 240)
    x = a * np.cos(tt)
    y = b * np.sin(tt)
    c, s = np.cos(rot), np.sin(rot)
    ax.plot(center[0] + c * x - s * y, center[1] + s * x + c * y, **kw)


ax = axes[1, 0]
cx, cy = 0.0, 0.15
phi = np.deg2rad(50)

ellipse(ax, (cx, cy), 0.78, 0.17, 0.0, color="0.55", lw=1.5, ls="--")
ax.annotate("", xy=(cx, cy + 0.78), xytext=(cx, cy),
            arrowprops=dict(arrowstyle="-|>", color="0.45", lw=1.6))
ax.text(cx - 0.07, cy + 0.82, r"$\hat n$", color="0.35", fontsize=14, ha="right")

ellipse(ax, (cx, cy), 0.78, 0.17, phi, color="#1f4e9c", lw=2.0)
ax.annotate("", xy=(cx + 0.78 * np.sin(phi), cy + 0.78 * np.cos(phi)),
            xytext=(cx, cy),
            arrowprops=dict(arrowstyle="-|>", color="#1f4e9c", lw=2.2))
ax.text(cx + 0.78 * np.sin(phi) + 0.05, cy + 0.78 * np.cos(phi),
        r"$\hat n'$", color="#1f4e9c", fontsize=14)

arc3 = np.linspace(0, phi, 80)
ax.plot(cx + 0.40 * np.sin(arc3), cy + 0.40 * np.cos(arc3), color="#c0392b", lw=1.5)
ax.text(cx + 0.225, cy + 0.42, r"$\theta$", color="#c0392b", fontsize=16)

ax.text(0.0, -0.55, r"$\theta\in[0,1]$ 对应转角 $[0,\pi]$", fontsize=12, ha="center")
ax.text(0.0, -0.85, "满偏 = 半圈，端点只算一次", fontsize=11.5, ha="center")
ax.text(0.0, -1.18, "倾角 = 圆盘朝向的偏移量", fontsize=11.5, ha="center")
ax.set_title("(c) 倾角：取值域与满偏", fontsize=13)

# ---------------- (d) 格点与链接 ----------------
ax = axes[1, 1]
p0, p1 = np.array([-0.95, 0.05]), np.array([0.95, 0.05])
ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#1f4e9c", lw=4.0,
        solid_capstyle="round")
ax.plot([p0[0]], [p0[1]], marker="o", ms=16, mfc="white", mec="black", mew=1.8)
ax.plot([p1[0]], [p1[1]], marker="o", ms=16, mfc="white", mec="black", mew=1.8)
ax.text(p0[0], p0[1] - 0.28, "格点", fontsize=11.5, ha="center")
ax.text(p1[0], p1[1] - 0.28, "格点", fontsize=11.5, ha="center")
ax.annotate("", xy=(0.20, 0.46), xytext=(-0.20, 0.46),
            arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=1.6))
ax.text(0.0, 0.55, "取向", color="#c0392b", fontsize=12, ha="center")
ax.text(0.0, -0.14, "长度因子", fontsize=12, ha="center")
ax.text(0.0, 1.05, "链接带两个读数", fontsize=12, ha="center")
ax.text(0.0, -0.78, "站点记录 = 相邻链接读数的合成\n写入的原址是链接",
        fontsize=11, ha="center", va="top")
ax.set_title("(d) 格点与链接两层", fontsize=13)

fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=170, bbox_inches="tight", facecolor="white")
print("saved:", OUT)
