# -*- coding: utf-8 -*-
"""p1277 出图：T1 dt 三点 log-log 与 T3 空间抽查（数据照抄正式档）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

# 左：T1 三点 log-log（照抄正式档）
ratios = [0.18, 0.09, 0.045]
dtv = [r * 0.02 for r in ratios]
l2v = [3.2947e-4, 1.6415e-4, 8.1655e-5]
ax1.loglog(dtv, l2v, "o-", color="#3d6bab", ms=8, label="实测三点")
dt_fit = np.linspace(8e-4, 4e-3, 50)
a, b = 0.09179316222335189, -1.0051620292230838e-06
ax1.loglog(dt_fit, np.abs(a * dt_fit + b), "--", color="#c76a4a",
           lw=1.2, label="拟合 L2=%.4f·dt %+.1e" % (a, b))
ax1.loglog(dt_fit, 1.6415e-4 * (np.array(dt_fit) / 1.8e-3) ** 1.0,
           ":", color="#7a7a7a", lw=1.2, label="纯一阶参考（斜率 1）")
ax1.set_xlabel("时间步长 dt（dx=0.02）")
ax1.set_ylabel("维持残差 L2（内区，t=0.36）")
ax1.set_title("T1 dt 三点扫描：log-log 斜率 1.006\n"
              "三点读数精确减半（2.007、2.011）")
ax1.legend(fontsize=9)
ax1.grid(True, which="both", alpha=0.3)

# 右：T3 空间侧抽查（固定 dt=0.0018）
dxs = ["dx=0.02（96³）", "dx=0.015（128³）"]
vals = [1.6415e-4, 1.6493e-4]
ax2.bar([0, 1], vals, width=0.5, color=["#3d6bab", "#4d9a6a"])
ax2.set_xticks([0, 1])
ax2.set_xticklabels(dxs)
ax2.set_ylabel("维持残差 L2（固定 dt=0.0018）")
ax2.set_title("T3 空间侧抽查：两档比值 1.005\n"
              "空间离散无辜（1253 号二维定案三维保持）")
for i, v in enumerate(vals):
    ax2.text(i, v * 1.02, "%.3e" % v, ha="center", fontsize=9)
ax2.set_ylim(0, max(vals) * 1.15)

fig.suptitle("第 1277 号：真三维 S3 收敛闸口径验收（判据全过，M3 达成）",
             fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig("images/p1277_convergence.png", dpi=150)
print("图已存 images/p1277_convergence.png")
