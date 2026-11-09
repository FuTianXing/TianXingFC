import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), facecolor="white")
fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.06, wspace=0.08)

colors = ["#b03a2e", "#27ae60", "#1f5fa8"]

# ---- A 三模式锁成三角 ----
ax = axes[0]
ang = np.deg2rad([90, 210, 330])
pts = np.c_[0.95 * np.cos(ang), 0.95 * np.sin(ang)]
for i in range(3):
    ax.plot([pts[i, 0], pts[(i + 1) % 3, 0]], [pts[i, 1], pts[(i + 1) % 3, 1]],
            color="#8a8a8a", lw=2.2)
for p, c in zip(pts, colors):
    ax.add_patch(plt.Circle(p, 0.16, color=c, alpha=0.9))
ax.add_patch(FancyBboxPatch((-0.16, -0.16), 0.32, 0.32, boxstyle="round,pad=0.03",
                            fill=True, facecolor="#f5f5f5", edgecolor="#333333", lw=2))
ax.text(0, -0.02, "锁", ha="center", va="center", fontsize=13, color="#333333")
ax.text(0, 1.42, "低能：三个模式不可分", ha="center", fontsize=11, color="#444444")
ax.text(0, -1.52, "$\\kappa_\\phi$ 把它们锁成一个联合体", ha="center", fontsize=11, color="#444444")
ax.set_title("A  锁定", fontsize=13)
ax.set_xlim(-1.6, 1.6)
ax.set_ylim(-1.65, 1.6)
ax.set_box_aspect(1)
ax.axis("off")

# ---- B 体内无单色，单色在边界 ----
ax = axes[1]
ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, color="#333333", lw=2))
for a in [90, 210, 330]:
    a0 = np.deg2rad(a)
    ax.plot([0, 0.98 * np.cos(a0)], [0, 0.98 * np.sin(a0)], color="#8a8a8a", lw=1.6)
for a, c in zip([90, 210, 330], colors):
    a0 = np.deg2rad(a)
    ax.add_patch(plt.Circle((1.0 * np.cos(a0), 1.0 * np.sin(a0)), 0.09, color=c, zorder=5))
ax.text(0, 0.28, "体内：无单色激发", ha="center", fontsize=11, color="#444444")
ax.text(0, 0.02, "三个模式合成一体", ha="center", fontsize=10, color="#666666")
ax.annotate("单色只能在边界", xy=(0.08, 0.97), xytext=(0.12, 1.34),
            fontsize=10.5, color="#1f5fa8",
            arrowprops=dict(arrowstyle="-|>", color="#1f5fa8", lw=1.3, mutation_scale=12))
ax.text(0, -1.52, "拓扑全息读法（条件性）", ha="center", fontsize=11, color="#444444")
ax.set_title("B  边界上的单色", fontsize=13)
ax.set_xlim(-1.55, 1.55)
ax.set_ylim(-1.65, 1.6)
ax.set_box_aspect(1)
ax.set_aspect("equal")
ax.axis("off")

# ---- C 锁的熔点 ----
ax = axes[2]
ax.annotate("", xy=(1.5, -0.2), xytext=(-1.4, -0.2),
            arrowprops=dict(arrowstyle="-|>", color="#333333", lw=2, mutation_scale=16))
ax.text(1.42, -0.42, "温度", ha="right", fontsize=11, color="#444444")
# 左端：完整三角
tri = np.array([[-1.05, 0.25], [-1.45, -0.02], [-0.65, -0.02]])
for i in range(3):
    ax.plot([tri[i, 0], tri[(i + 1) % 3, 0]], [tri[i, 1], tri[(i + 1) % 3, 1]],
            color="#8a8a8a", lw=1.8)
for p, c in zip(tri, colors):
    ax.add_patch(plt.Circle(p, 0.08, color=c))
ax.text(-1.05, 0.48, "锁定", ha="center", fontsize=11, color="#444444")
# 临界虚线
ax.plot([0.15, 0.15], [-0.9, 0.72], ls="--", color="#b03a2e", lw=1.4)
ax.text(0.15, 0.82, "$\\approx 160$ MeV", ha="center", fontsize=10.5, color="#b03a2e")
# 右端：散开
for p, c in zip([(0.72, 0.34), (1.05, 0.02), (1.32, 0.36)], colors):
    ax.add_patch(plt.Circle(p, 0.08, color=c, alpha=0.9))
ax.text(1.02, 0.62, "熔化", ha="center", fontsize=11, color="#444444")
ax.text(0, -1.52, "加热到锁定熔化，禁令就撤了", ha="center", fontsize=11, color="#444444")
ax.set_title("C  锁有熔点", fontsize=13)
ax.set_xlim(-1.55, 1.55)
ax.set_ylim(-1.65, 1.6)
ax.set_box_aspect(1)
ax.axis("off")

fig.savefig("images/kepu_confinement_lock.png", dpi=160, facecolor="white")
print("saved")
