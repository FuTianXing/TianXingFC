"""B12 外部对表图：LiF 与 NaCl 的 eps(w) 与禁带（2026-12-13）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def eps(w, to, lo):
    b2 = lo ** 2 - to ** 2
    return 1.0 + b2 / (to ** 2 - w ** 2)


w = np.linspace(100.0, 800.0, 1399)

fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
for to, lo, name, color in [(312.0, 660.0, "LiF", "C0"), (164.0, 264.0, "NaCl", "C1")]:
    e = eps(w, to, lo)
    ax.plot(w, e, color=color, label=f"{name}（TO={to:.0f}, LO={lo:.0f} cm$^{{-1}}$）")
    m = (w >= to) & (w <= lo)
    ax.fill_between(w[m], e[m], 0, color=color, alpha=0.15)

ax.axhline(0.0, color="k", lw=0.8)
ax.set_xlim(100, 800)
ax.set_ylim(-8, 12)
ax.set_xlabel("频率（cm$^{-1}$）")
ax.set_ylabel(r"$\varepsilon(\omega)$")
ax.set_title("B12 结构对表：带内 $\\varepsilon<0$（阴影），带边为 TO/LO")
ax.legend(loc="upper right", fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("验证脚本/图-b12b13-离子晶体禁带.png")
print("saved")
