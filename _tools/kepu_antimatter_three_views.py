import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), facecolor="white")
fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.06, wspace=0.08)

# ---- 面板 A：同一片水，两种旋向 ----
ax = axes[0]
th = np.linspace(0, 3.3 * np.pi, 400)
r = 0.05 + 0.072 * th
for sign, cx, color in [(1, -0.92, "#1f5fa8"), (-1, 0.92, "#b03a2e")]:
    x = cx + r * np.cos(sign * th)
    y = r * np.sin(sign * th)
    ax.plot(x, y, color=color, lw=2.4)
ax.text(-0.92, 1.42, "绕数 $W=+1$", ha="center", color="#1f5fa8", fontsize=12)
ax.text(0.92, 1.42, "绕数 $W=-1$", ha="center", color="#b03a2e", fontsize=12)
ax.text(0, -1.72, "同一片水，旋向相反", ha="center", fontsize=11, color="#444444")
ax.set_title("A  同一片水面上的两个旋涡", fontsize=13)
ax.set_xlim(-1.9, 1.9)
ax.set_ylim(-1.9, 1.9)
ax.set_box_aspect(1)
ax.set_aspect("equal")
ax.axis("off")

# ---- 面板 B：螺距的左右手（模具） ----
ax = axes[1]
for offset, sign, color, label in [(0.62, 1, "#1f5fa8", "右旋（$\\varepsilon$ 的一种取值）"),
                                   (-0.62, -1, "#b03a2e", "左旋（$\\varepsilon$ 的另一种取值）")]:
    ax.plot([0, 4 * np.pi], [offset - 0.3, offset - 0.3], color=color, lw=0.9, ls=":")
    ax.plot([0, 4 * np.pi], [offset + 0.3, offset + 0.3], color=color, lw=0.9, ls=":")
    for x0 in np.arange(0.05, 4 * np.pi - 0.35, 0.42):
        ax.plot([x0, x0 + 0.34], [offset - 0.3 * sign, offset + 0.3 * sign],
                color=color, lw=1.9)
ax.text(2 * np.pi, 1.42, "右旋（$\\varepsilon$ 的一种取值）", ha="center", color="#1f5fa8", fontsize=12)
ax.text(2 * np.pi, -1.42, "左旋（$\\varepsilon$ 的另一种取值）", ha="center", color="#b03a2e", fontsize=12)
ax.text(2 * np.pi, -1.72, "换模具只得到镜像版，不是反物质", ha="center", fontsize=11, color="#444444")
ax.set_title("B  螺纹的旋向是模具属性", fontsize=13)
ax.set_xlim(-0.25, 4 * np.pi + 0.25)
ax.set_ylim(-1.9, 1.9)
ax.set_box_aspect(1)
ax.axis("off")

# ---- 面板 C：对消与波纹 ----
ax = axes[2]
th = np.linspace(0, 2.6 * np.pi, 350)
r = 0.04 + 0.06 * th
for sign, cx, color in [(1, -0.62, "#1f5fa8"), (-1, 0.62, "#b03a2e")]:
    x = cx + r * np.cos(sign * th)
    y = r * np.sin(sign * th)
    ax.plot(x, y, color=color, lw=2.2)
for rr, alpha in [(0.78, 0.65), (0.98, 0.5), (1.18, 0.35), (1.38, 0.22)]:
    ax.add_patch(plt.Circle((0, 0), rr, fill=False, color="#7a7a7a", lw=1.0, alpha=alpha))
ax.annotate("", xy=(1.68, 0), xytext=(1.42, 0),
            arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.6, mutation_scale=16))
ax.text(0, -1.72, "荷对消，能量以波散出", ha="center", fontsize=11, color="#444444")
ax.set_title("C  两个反向旋涡彼此抹平", fontsize=13)
ax.set_xlim(-1.9, 1.9)
ax.set_ylim(-1.9, 1.9)
ax.set_box_aspect(1)
ax.set_aspect("equal")
ax.axis("off")

fig.savefig("images/kepu_antimatter_three_views.png", dpi=160, facecolor="white")
print("saved")
