# -*- coding: utf-8 -*-
"""p1266 出图：K2 收敛与 K3 CFL 两档 L2(t)（数据照抄正式档日志）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

# 左：K2 解析对照相对差两档（照抄正式档输出）
dxs = [0.01, 0.005]
rels = [1.450e-3, 4.488e-4]
ax1.bar([0, 1], rels, width=0.5, color=["#7f9fc7", "#3d6bab"])
ax1.set_xticks([0, 1])
ax1.set_xticklabels(["dx=0.01", "dx=0.005"])
ax1.axhline(1e-3, color="crimson", ls="--", lw=1, label="细档判据阈 1e-3")
ax1.set_ylabel("解析对照 max 相对差")
ax1.set_title("K2 正则化剖面解析 d2 对照\n（收敛比 3.2，二阶带内）")
ax1.legend(fontsize=9)
ax1.set_yscale("log")

# 右：K3 两档 L2(t)（照抄正式档检查点）
t_pts = [100, 200, 300, 400]
l2_009 = [1.950e-4, 2.465e-4, 1.800e-4, 2.314e-4]
l2_015 = [4.333e-4, 3.198e-4, 5.556e-4, 3.980e-4]
ax2.plot(t_pts, l2_009, "o-", color="#3d6bab", label="dt/dx=0.09（M0 档）")
ax2.plot(t_pts, l2_015, "s--", color="#c76a4a", label="dt/dx=0.15（登记级）")
ax2.set_xlabel("步数")
ax2.set_ylabel("维持残差 L2（内区）")
ax2.set_title("K3 三维 CFL 冒烟（v=0.2 带井）\n两档 400 步均稳定、无增长")
ax2.legend(fontsize=9)

fig.suptitle("第 1266 号：真三维 S1 装置与静档器械（正式档，0 项 FAIL）",
             fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig("images/p1266_k2_k3.png", dpi=150)
print("图已存 images/p1266_k2_k3.png")
