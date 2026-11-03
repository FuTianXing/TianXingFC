# -*- coding: utf-8 -*-
"""p1269 出图：V1 三档 L2(t) 与 P1 稳定界三档（数据照抄正式档日志）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

# 左：V1 三档 L2(t)（照抄正式档检查点）
t_pts = [277, 554, 831, 1111]
l2_full = [1.260e-4, 9.525e-5, 1.219e-4, 1.817e-4]
l2_under = [5.835e-3, 1.455e-2, 2.061e-2, 1.772e-2]
l2_free = [3.410e-1, 9.052e-1, 1.312e0, 1.182e0]  # 照抄日志
ax1.semilogy(t_pts, l2_full, "o-", color="#3d6bab", label="full（维持兑现）")
ax1.semilogy(t_pts, l2_under, "s--", color="#c76a4a", label="under（缺运动学源）")
ax1.semilogy(t_pts, l2_free, "^:", color="#7a7a7a", label="free（无源对照）")
ax1.set_xlabel("步数（t_end=1.5）")
ax1.set_ylabel("维持漂移 L2（内区）")
ax1.set_title("V1 三维维持区分度（128³、v=0.2）\n区分比 97.6、free/full 6507")
ax1.legend(fontsize=9)

# 右：P1 三档 L2(t)（照抄）
t4 = [100, 200, 300, 400]
p015 = [4.333e-4, 3.198e-4, 5.556e-4, 3.980e-4]
p020 = [5.107e-4, 5.919e-4, 5.309e-4, 6.748e-4]
p025 = [5.184e-4, 9.905e-4, 7.519e-4, 1.009e-3]
ax2.plot(t4, p015, "o-", color="#3d6bab", label="dt/dx=0.15")
ax2.plot(t4, p020, "s--", color="#4d9a6a", label="dt/dx=0.20")
ax2.plot(t4, p025, "^:", color="#c76a4a", label="dt/dx=0.25")
ax2.set_xlabel("步数（400 步）")
ax2.set_ylabel("维持漂移 L2（内区）")
ax2.set_title("P1 稳定界补测（64³、v=0.2 带井）\n三档全稳：实测界 >0.25（预算 0.102 远保守）")
ax2.legend(fontsize=9)

fig.suptitle("第 1269 号：真三维 S2 三维维持判据（正式档，判据全过、M2 达成）",
             fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig("images/p1269_sustain.png", dpi=150)
print("图已存 images/p1269_sustain.png")
