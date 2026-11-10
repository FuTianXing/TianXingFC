# -*- coding: utf-8 -*-
"""科普配图：投影在相位通道、记录在层数通道（示意）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [name]
        break
plt.rcParams["axes.unicode_minus"] = False

N = 12
i = np.arange(N)
p = np.sin(np.pi * (i + 0.5) / N) ** 2
p = p / p.sum()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))

ax1.bar(i, p, color="#1f4e79", width=0.62, alpha=0.9)
ax1.plot(i, p, color="#a8442a", lw=1.6, ls="--")
ax1.set_xlabel("档位 $i$")
ax1.set_ylabel("权重 $p_i$")
ax1.set_title("(a) 相位通道：投影在这里算权重", fontsize=11)
ax1.set_xticks(i)
ax1.set_ylim(0, max(p) * 1.25)
ax1.grid(True, axis="y", ls=":", alpha=0.45)

steps = [0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4]
t = np.arange(len(steps))
ax2.step(t, steps, where="post", color="#a8442a", lw=2.0)
ax2.scatter(t, steps, color="#a8442a", s=14, zorder=3)
ax2.set_xlabel("时间（未标度）")
ax2.set_ylabel("计数器读数")
ax2.set_yticks(range(5))
ax2.set_title("(b) 层数通道：记录只写整数", fontsize=11)
ax2.grid(True, ls=":", alpha=0.45)
ax2.set_ylim(-0.3, 4.6)

fig.tight_layout()
fig.savefig("images/kepu_measure_two_channels.png", dpi=170)
print("saved")
