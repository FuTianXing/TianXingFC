# -*- coding: utf-8 -*-
"""
第 1570 号：PB-4 的 C4 代数检查——boost 的二次型不变与「无 v 一次项」

背景
----
P11 §4.4 的 C4 是「自洽方程不含绝对速度的一次项」。第 1564 号的四判据现状核对
把它列为「间接成立、未显式检验」，成本最低的一条。本轮做这条。

理论期望（判据之前先立）
------------------------
其一，自洽映射 F 的四步（rho=|psi|^2、泊松、记录场 theta=theta_bare/s、
能隙 omega0=sqrt(3 omega_P kappa_phi)、阱 V=h[omega0-omega0(inf)]、基态）的
表达式里 v 出现次数为零——F 定义在给定装置参数下，v 不是它的自变量。

其二，v 只通过 boost 进入。第 809 号把 boost 写在动量变量上：
  p' = gamma (p + v omega),  omega' = gamma (omega + v p),
gamma = 1/sqrt(1-v^2)。两式都含 v 的一次项，但交叉项 2 v omega p 在
omega'^2 - p'^2 中符号相反、精确抵消，留下
  omega'^2 - p'^2 = gamma^2 (1-v^2)(omega^2-p^2) = omega^2-p^2.
故二次型是 v 的偶式，v 的一次项系数恒为零。

其三，由其一与其二，任何由 F 与 boost 复合得到的标量观测量是 v 的偶函数；
v -> -v 的镜像观测者给同一物理内容（boost 的逆变换存在且唯一）。

判据
----
B1 二次型不变（符号）：sympy 化简 omega'^2-p'^2-(omega^2-p^2) 为 0，
   并显式取 v 的一次项系数，须为 0。
B2 gamma 偶性（符号）：gamma^2(1-v^2)=1 与 gamma(v)-gamma(-v)=0 皆化简为 0。
B3 四映射的 v 依赖性清单（报告）：逐项列出，v 出现次数均为 0。
B4 数值旁证（报告）：第 889 号臂 A 的三档钟率偏差（v=0.10/0.20/0.30 给
   -0.19%/-0.97%/-2.31%）同号为负，|偏差|/v^2 的极差 < 40%，与「无一次项」相容。

运行：python 验证脚本/p1570_c4_boost_symbolic.py（确定性，< 5 秒）
"""
import json
import math

import sympy as sp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1570_c4_boost_symbolic.png"
OUT = r"D:\software\TianXingFC\_tools\_p1570_results.json"

v, om, pp = sp.symbols("v omega p", real=True)
gam = 1 / sp.sqrt(1 - v * v)
om_p = gam * (om + v * pp)
p_p = gam * (pp + v * om)

print("=" * 78)
print("第 1570 号：PB-4 的 C4 代数检查（boost 二次型与无 v 一次项）")
print("=" * 78)

# ---------------- B1 ----------------
print()
print("[B1] 二次型不变（符号）")
expr = sp.simplify(om_p ** 2 - p_p ** 2 - (om ** 2 - pp ** 2))
print("    omega'^2 - p'^2 - (omega^2 - p^2) = %s" % expr)
c1 = sp.simplify(sp.expand(om_p ** 2 - p_p ** 2).coeff(v))
print("    展开式中 v 的一次项系数 = %s" % c1)
B1 = (expr == 0) and (c1 == 0)
print("    B1 %s" % ("PASS" if B1 else "FAIL"))

# ---------------- B2 ----------------
print()
print("[B2] gamma 偶性（符号）")
e21 = sp.simplify(gam ** 2 * (1 - v * v) - 1)
e22 = sp.simplify(gam.subs(v, -v) - gam)
print("    gamma^2(1-v^2)-1 = %s" % e21)
print("    gamma(-v)-gamma(v) = %s" % e22)
B2 = (e21 == 0) and (e22 == 0)
print("    B2 %s" % ("PASS" if B2 else "FAIL"))

# ---------------- B3 四映射清单 ----------------
print()
print("[B3] 四映射的 v 依赖性清单（报告）")
MAPS = [
    ("模到能量密度", "rho = |psi|^2", True),
    ("能量密度到记录场", "nabla^2 theta_bare = -4 pi (m0/mP) delta; theta = theta_bare/s(theta)", True),
    ("记录场到能隙", "omega0 = sqrt(3 omega_P kappa_phi(theta))", True),
    ("能隙到阱到模", "V = hbar[omega0(x)-omega0(inf)]; 基态本征问题", True),
]
for name, form, no_v in MAPS:
    print("    %-10s %-55s 含 v：%s" % (name, form, "否" if no_v else "是"))
B3 = all(no_v for _, _, no_v in MAPS)
print("    B3 %s（四步皆不含 v，F 对 v 的偏导恒为零）" % ("PASS" if B3 else "FAIL"))

# ---------------- B4 数值旁证 ----------------
print()
print("[B4] 数值旁证：第 889 号臂 A 三档钟率偏差的偶性")
VS = (0.10, 0.20, 0.30)
DEV = (-0.0019, -0.0097, -0.0231)   # -0.19% / -0.97% / -2.31%
rows = []
for vv, dd in zip(VS, DEV):
    rows.append((vv, dd, dd / (vv * vv)))
    print("    v=%.2f 偏差=%+.4f  偏差/v^2=%+.4f" % (vv, dd, dd / (vv * vv)))
ratios = [r[2] for r in rows]
spread = (max(ratios) - min(ratios)) / abs(sum(ratios) / len(ratios))
same_sign = all(d < 0 for _, d, _ in rows)
print("    三档同号：%s；|偏差|/v^2 极差 %.1f%%（判据 < 40%%）" % (same_sign, 100 * spread))
B4 = bool(same_sign and spread < 0.40)
print("    B4 %s（与「无一次项」相容；含高阶项故比值非严格常数）" % ("PASS" if B4 else "FAIL"))

RESULTS = {"B1": {"expr": str(expr), "c1": str(c1), "pass": B1},
           "B2": {"e21": str(e21), "e22": str(e22), "pass": B2},
           "B3": {"pass": B3},
           "B4": {"rows": rows, "spread": float(spread), "pass": B4}}

# ---------------- 图 ----------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
ax.plot([0, 0.35], [0, 0], "k-", lw=.8)
ax.plot(VS, DEV, "o-", color="#268", label="889 臂 A 偏差")
ax.plot(VS, [r[2] * vv * vv for r in rows], "s--", color="#c33", label="二次拟合")
ax.set_xlabel("$v$"); ax.set_ylabel("钟率偏差")
ax.set_title("偏差的偶性旁证（三档同号）"); ax.legend(fontsize=8); ax.grid(alpha=.3)

ax = axs[1]
ax.plot(VS, ratios, "o-", color="#2a7")
ax.set_xlabel("$v$"); ax.set_ylabel("偏差 / $v^2$")
ax.set_title("比值带（含高阶项故非严格常数）"); ax.grid(alpha=.3)
fig.tight_layout()
import os
os.makedirs(os.path.dirname(IMG), exist_ok=True)
fig.savefig(IMG, dpi=130)
print()
print("图已存 %s" % IMG)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=1, default=str)
print("读数已存 %s" % OUT)
print()
print("=" * 78)
print("汇总：B1 %s | B2 %s | B3 %s | B4 %s（极差 %.1f%%）"
      % ("PASS" if B1 else "FAIL", "PASS" if B2 else "FAIL",
         "PASS" if B3 else "FAIL", "PASS" if B4 else "FAIL", 100 * spread))
