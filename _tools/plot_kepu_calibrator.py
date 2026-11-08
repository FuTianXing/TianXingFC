# -*- coding: utf-8 -*-
"""科普配图：校准的擦除器与保险柜（四面板示意）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
xs = np.linspace(0, 10, 400)

# 面板1：擦除器——扭结被全域重拨抹平
ax = axes[0]
prof = 2 * np.pi / (1 + np.exp(-(xs - 5) / 0.8))
ax.plot(xs, prof / (2 * np.pi), color="#c76a4a", lw=2, label="擦除前：扭结")
ax.plot(xs, np.zeros_like(xs), color="#3d6bab", lw=2.5,
        label="擦除后：全部归基准")
ax.annotate("整圈扭结", xy=(5, 0.5), xytext=(2.2, 0.72),
            arrowprops=dict(arrowstyle="->", color="gray"), fontsize=9)
ax.set_title("① 校准平时是擦除器\n（无保险柜时，扭结连绕数一起抹平）",
             fontsize=10)
ax.set_xlabel("位置")
ax.set_ylabel("标架朝向（圈）")
ax.set_ylim(-0.15, 1.15)
ax.legend(fontsize=8, loc="center right")

# 面板2：保险柜——盲区保住一段，边界失配
ax = axes[1]
rc = 1.6
th = 2 * np.pi / (1 + np.exp(-(xs - 5) / 0.8))
kept = np.where(np.abs(xs - 5) <= rc, th, 0.0)
ax.plot(xs, th / (2 * np.pi), color="#bbbbbb", lw=1.2, ls="--",
        label="原扭结")
ax.plot(xs, kept / (2 * np.pi), color="#3d6bab", lw=2.5,
        label="重拨后：柜内保留、柜外归零")
ax.axvspan(5 - rc, 5 + rc, color="#f2d16b", alpha=0.35)
ax.annotate("保险柜（校准盲区）", xy=(5, 0.55), xytext=(6.6, 0.85),
            arrowprops=dict(arrowstyle="->", color="gray"), fontsize=9)
ax.annotate("边界落差\n（失锁处）", xy=(5 + rc, 0.09), xytext=(7.4, 0.38),
            arrowprops=dict(arrowstyle="->", color="gray"), fontsize=9)
ax.set_title("② 锚核是保险柜\n（柜内扭结活下来，边界出现失锁）", fontsize=10)
ax.set_xlabel("位置")
ax.set_ylim(-0.15, 1.15)
ax.legend(fontsize=8, loc="center right")

# 面板3：波穿过失锁区——透明
ax = axes[2]
xw = np.linspace(0, 10, 800)
wave = np.exp(-((xw - 2.2) ** 2) / 1.2) * np.cos(6 * xw)
wave2 = np.exp(-((xw - 7.6) ** 2) / 1.2) * np.cos(6 * xw)
ax.plot(xw, wave, color="#3d6bab", lw=1.5, label="入射波包")
ax.plot(xw, wave2 + 0.0, color="#4d9a6a", lw=1.5, label="穿出波包（不减速）")
ax.axvspan(4, 6, color="#c9c9c9", alpha=0.5)
ax.text(5, 0.62, "失锁区\n（透明）", ha="center", fontsize=9)
ax.set_title("③ 失锁区不挡波\n（只留相位记号，不改速度）", fontsize=10)
ax.set_xlabel("位置")
ax.set_ylim(-1.3, 1.3)
ax.legend(fontsize=8, loc="upper left")

# 面板4：二维面积账——一块块圆盘
ax = axes[3]
rng = np.random.default_rng(7)
for cx, cy in ((3, 3), (7, 3), (3, 7), (7, 7), (5, 5)):
    circ = plt.Circle((cx, cy), 1.0, color="#f2d16b", alpha=0.55)
    ax.add_patch(circ)
for cx, cy in ((3, 3), (7, 3), (3, 7), (7, 7), (5, 5)):
    ax.plot(cx, cy, "o", color="#c76a4a", ms=5)
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.set_aspect("equal")
ax.set_title("④ 平面上的面积账\n（一块块圆盘独立相加，互不干涉）",
             fontsize=10)
ax.set_xlabel("平面位置")

fig.suptitle("校准的擦除器与保险柜：缺陷、失锁与透明的面积账", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig("images/kepu_calibrator_eraser_safe.png", dpi=150)
print("图已存 images/kepu_calibrator_eraser_safe.png")
