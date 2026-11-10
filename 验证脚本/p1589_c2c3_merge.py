# -*- coding: utf-8 -*-
"""
第 1589 号：PB-4 的 C2 与 C3 合并轮——低 v 退化的幂次与自撑 gamma 链

背景
----
C2 的对象已改三次（收缩阱读数→格点壳→激发谱），三次都不适用：
初版对象随 2026-10-24 的 boost 更正作废；重述的格点壳对自撑基态无实 p
（1577）；激发谱对自由壳偏离 3.6%（1586 的 E1）。
C3 已由 1586 的 E2 成立：自撑 gamma 链 0.282 <= 0.64 <= 1.29，残道 0.358。
本轮判 C2 的实质内容是否已被 C3 的链条覆盖——即「低 v 退化」的可判量
是否就是「偏差按 v^2 走且系数落在自撑链内」。

理论期望（判据之前先立）
------------------------
C2 的三种表述共同想说的是「低 v 时回到已知极限」。已知极限有两条：
格点壳（对象不适用，见上）与静止解（boost 构造在 v->0 必然回退，属构造恒真）。
真正有内容的「退化」只剩一条：运动量的 v 展开系数——由 C4 的偶性定理，
奇次项为零，故一阶非零的只能是对比对象；若偏差按 v 而非 v^2 走，说明
退化分支错。故判据量是「偏差的幂次」：用 v 归一与 v^2 归一两种口径的
极差比较，v^2 归一的极差显著更小即判幂次为 2。

判据
----
F1（主判据）：第 889 号臂 B 的三档钟率偏差（v=0.10/0.20/0.30 给
   -1.7%/-5.8%/-12.1%）按 v 归一与按 v^2 归一的极差比较；
   v^2 归一的极差 < v 归一极差的一半，判「偏差按 v^2 走」。
F2（报告）：合并的合法性——C2 的三次对象与 C3 的链条是否覆盖同一内容，
   以及合并后 PB-4 的判据表（C1、C2'、C4）。
   C2' 的内容为「低 v 退化 = v^2 幂次（F1）+ 系数落在自撑链内（1586 的 E2）」。

运行：python 验证脚本/p1589_c2c3_merge.py（确定性，< 5 秒）
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1589_c2c3_merge.png"
OUT = r"D:\software\TianXingFC\_tools\_p1589_results.json"

# 第 889 号臂 B（自撑，lab 直算源）的三档读数
VS = np.array([0.10, 0.20, 0.30])
DEV = np.array([0.017, 0.058, 0.121])   # 绝对值：1.7% / 5.8% / 12.1%


def spread(a):
    a = np.asarray(a, float)
    return float((a.max() - a.min()) / a.mean())


print("=" * 78)
print("第 1589 号：PB-4 的 C2/C3 合并轮")
print("=" * 78)

# ---------------- F1 幂次 ----------------
print()
print("[F1] 889 臂 B 三档偏差的幂次")
r1 = DEV / VS
r2 = DEV / VS ** 2
for i, v in enumerate(VS):
    print("    v=%.2f 偏差=%.1f%%  /v=%.4f  /v^2=%.4f" % (v, 100 * DEV[i], r1[i], r2[i]))
s1, s2 = spread(r1), spread(r2)
print("    极差：按 v 归一 %.1f%%，按 v^2 归一 %.1f%%" % (100 * s1, 100 * s2))
print("    判据：v^2 归一的极差 < v 归一的一半（%.1f%%）" % (50 * s1))
F1 = bool(s2 < 0.5 * s1)
print("    F1 %s：偏差按 v^2 走" % ("PASS" if F1 else "FAIL"))

# ---------------- F2 合并 ----------------
print()
print("[F2] 合并的合法性（报告）")
print("    C2 的三次对象：")
print("      其一 收缩阱读数（0.054%/1.310%/7.853%）——随 2026-10-24 boost 更正作废")
print("      其二 格点壳 omega^2=1+p^2——对自撑基态无实 p（1577 的 D1）")
print("      其三 激发谱落壳——对自由壳偏离 3.6%，V_rms 与 omega 同量级（1586 的 E1）")
print("    C3 的链条：0.282（地板）<= 0.64（协变源）<= 1.29（lab 直算）")
print("    合并结论：C2 的可判内容 = 低 v 退化的幂次（F1）+ 系数落在链内（1586 E2）")
print("    合并后 PB-4 判据表：C1（1560）、C2'（合并，本条 + 1586）、C4（1570）")

RESULTS = {"F1": {"r1": r1.tolist(), "r2": r2.tolist(),
                  "spread1": s1, "spread2": s2, "pass": F1},
           "F2": "见注记 §5"}

# ---------------- 图 ----------------
fig, ax = plt.subplots(1, 1, figsize=(7.2, 4.2))
ax.plot(VS, DEV, "o-", color="#268", label="偏差实测")
ax.plot(VS, np.polyval(np.polyfit(VS, DEV, 2), VS), "--", color="#c33",
        label="$v^2$ 拟合")
ax.plot(VS, np.polyval(np.polyfit(VS, DEV, 1), VS), ":", color="#888",
        label="$v$ 拟合")
ax.set_xlabel("$v$"); ax.set_ylabel("钟率偏差")
ax.set_title("臂 B 偏差的幂次：$v^2$ 优于 $v$"); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout()
os.makedirs(os.path.dirname(IMG), exist_ok=True)
fig.savefig(IMG, dpi=130)
print()
print("图已存 %s" % IMG)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=1)
print("读数已存 %s" % OUT)
print()
print("=" * 78)
print("汇总：F1 %s（v^2 极差 %.1f%% 对 v 极差 %.1f%%）| F2 报告"
      % ("PASS" if F1 else "FAIL", 100 * s2, 100 * s1))
