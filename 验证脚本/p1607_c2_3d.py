# -*- coding: utf-8 -*-
"""
第 1607 号：PB-4 的 C2' 三维版——物理层同构与协议层分离

背景
----
第 1589 号把 C2 与 C3 合并为 C2'（低 v 退化 = 幂次 v^2 加自撑 gamma 链），模型档
判据表收为三条。C2' 的三维版一直未做。第 1104 号给了三维口径甲的拆账，并判
「口径甲正负号是维度问题」；第 1151 号把该判语改判为「正负号是读数协议与准模
物理的复合」——同一个三维准模态，固定点读数给甲比 +1.88、移动点给 -0.43，
反号不需要任何物理差异。统一到移动点协议后，两维准模甲比同号同量级。

本轮不做新模拟，只把 1104/1151 的读数并排，判 C2' 的三维版是否与一维同构。

理论期望（判据之前先立）
------------------------
若三维与一维的准模物理同构，则统一协议下的准模甲比（系数 s，甲比 = 1+s v^2）
应同号且量级相近（参数不同，数值不可逐位比较，判据只看符号与量级比）。
协议层（固定点 vs 移动点）在三维给 +2.31 量级的差、在一维给 -1.5v^2 的扣除，
两者都是协议产物，不应进入物理层的比较。

判据
----
S1（主判据）：统一到移动点协议后，两维准模甲比同号（负），且实测比值
   |s_3d/s_1d| 与解析比值 |s_3d^an/s_1d^an| 都落在 [0.5, 2]。
S2（报告）：协议层两维同源——三维的固定点/移动点差与一维的 -1.5v^2 扣除
   同量级，皆读数协议产物（第 1151 号已登记）。
S3（报告）：C2' 三维版的结论——物理层同构成立、协议层已登记、数值不可跨维比较。

运行：python 验证脚本/p1607_c2_3d.py（确定性，< 5 秒）
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1607_c2_3d.png"
OUT = r"D:\software\TianXingFC\_tools\_p1607_results.json"

# 第 1104/1151 号的读数（引用，不重算）
S1D_MOV = -0.295      # 一维准模甲比系数（移动点协议，1151 §三）
S3D_MOV = -0.426      # 三维准模甲比系数（移动点协议，1151 F3；含 v=0.2 伪影档）
S1D_AN = -0.29        # 一维解析值（1151）
S3D_AN = -0.25        # 三维解析值（1151）
S3D_FIX = +1.88       # 三维固定点读数（1151 F4）
S3D_MOV_RAW = -0.43   # 三维移动点读数（1151 F4）
V1_SLOPE = 1.4656     # 一维乙比 $1-$乙 对 v^2 斜率（1104 N2）
V3_MOT = 1.6688       # 三维运动分量斜率（1151 F2）
V3_WELL = -0.2480     # 三维井深分量斜率（1151 F2）

print("=" * 78)
print("第 1607 号：PB-4 的 C2' 三维版（物理层同构与协议层分离）")
print("=" * 78)

# ---------------- S1 ----------------
print()
print("[S1] 统一到移动点协议的两维准模甲比")
r_meas = abs(S3D_MOV / S1D_MOV)
r_an = abs(S3D_AN / S1D_AN)
print("    一维：实测 %.3f，解析 %.2f" % (S1D_MOV, S1D_AN))
print("    三维：实测 %.3f，解析 %.2f" % (S3D_MOV, S3D_AN))
print("    同号（负）：%s" % (S1D_MOV < 0 and S3D_MOV < 0))
print("    实测量级比 %.3f，解析量级比 %.3f（判据带 [0.5, 2]）" % (r_meas, r_an))
S1 = bool(S1D_MOV < 0 and S3D_MOV < 0
          and 0.5 <= r_meas <= 2.0 and 0.5 <= r_an <= 2.0)
print("    S1 %s：两维准模物理同构" % ("PASS" if S1 else "FAIL"))

# ---------------- S2 ----------------
print()
print("[S2] 协议层（报告）：两维的协议差同源")
d3 = S3D_FIX - S3D_MOV_RAW
print("    三维：固定点 %.2f 对移动点 %.2f，差 %.2f" % (S3D_FIX, S3D_MOV_RAW, d3))
print("    一维：乙比 $1-$乙 对 $v^2$ 斜率 %.4f（第 1104 号 N2，即那笔 -1.5v^2 扣除）"
      % V1_SLOPE)
print("    判定：两者的量级都在 1 至 2.5，皆读数协议产物（1151 已登记）")
S2 = bool(1.0 <= abs(d3) <= 3.0 and 1.0 <= V1_SLOPE <= 2.0)
print("    S2 %s（报告项，判定量级同带）" % ("PASS" if S2 else "FAIL"))

# ---------------- S3 ----------------
print()
print("[S3] C2' 三维版的结论（报告）")
print("    三维两分：运动分量 +%.4f、井深分量 %+.4f（反号，与一维 934/936 同号拆账形态不同）"
      % (V3_MOT, V3_WELL))
print("    物理层：准模甲比同号同量级（S1）")
print("    协议层：固定/移动差 %.2f 与一维 %.2f 同带（S2）" % (d3, V1_SLOPE))
print("    结论：C2' 的三维版与一维同构，数值不可跨维比较（κ=2e-4 vs 1.2、阱宽 8 vs 3.3）")

RESULTS = {"S1": {"s1d": S1D_MOV, "s3d": S3D_MOV, "s1d_an": S1D_AN,
                  "s3d_an": S3D_AN, "ratio_meas": r_meas, "ratio_an": r_an,
                  "pass": S1},
           "S2": {"d3": d3, "v1_slope": V1_SLOPE, "pass": S2},
           "S3": {"v3_mot": V3_MOT, "v3_well": V3_WELL}}

# ---------------- 图 ----------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
labels = ["一维解析", "一维实测", "三维解析", "三维实测"]
vals = [S1D_AN, S1D_MOV, S3D_AN, S3D_MOV]
colors = ["#888", "#268", "#c99", "#c33"]
ax.bar(labels, vals, color=colors)
ax.axhline(0, color="k", lw=.8)
ax.set_ylabel("准模甲比系数 $s$")
ax.set_title("移动点协议：两维同号（S1）")
ax.grid(alpha=.3, axis="y")

ax = axs[1]
ax.bar(["三维\n固定点", "三维\n移动点", "一维\n乙比斜率"], [S3D_FIX, S3D_MOV_RAW, V1_SLOPE],
       color=["#c33", "#268", "#2a7"])
ax.axhline(0, color="k", lw=.8)
ax.set_ylabel("系数")
ax.set_title("协议层同带：固定/移动差与一维扣除（S2）")
ax.grid(alpha=.3, axis="y")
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
print("汇总：S1 %s（实测比 %.2f、解析比 %.2f）| S2 %s（差 %.2f 对 %.2f）"
      % ("PASS" if S1 else "FAIL", r_meas, r_an,
         "PASS" if S2 else "FAIL", d3, V1_SLOPE))
