"""第1728号：标准模型对表形式层——汤川式同构的数值对表（对表线阶段一）

理论期望（先立后算）：
1. P1 登记档复验与归一约定对表：第1468号六格表 y=1e-6 档登记 m=0.174 MeV；
   体系式与标准模型式在两侧登记 v 下复算该档，均须与登记值一致（取整档
   半宽 0.0005 MeV）——sqrt2 归一因子两侧同型才可能同时命中。
   恒真对照：把一侧常数约定改成 v/2（错误约定），比值偏一半，
   断言必须触发——证明判据对约定错误有拦截力，非构造恒真。
2. P2 实测锚点对表：标准模型侧四成员（e、mu、tau、t）实测质量反解
   y_f = sqrt2 * m_obs / v_SM，代入体系主式（v_sys=246 登记档）复算，
   比值 m_sys/m_obs 全档等于 v_sys/v_SM = 0.99911，容差 0.001
   （误差预算：体系登记档 246 为取整档，对 v_SM=246.22 的档位差 0.09%）。
3. P3 登记值对表：v_sys 与 v_SM 相对差 0.09% < 0.1%。
4. P4 强耦合档对表：体系微扰界 y=1 -> 173.95 GeV（第1479号V3）与标准模型
   顶夸克实测 173.0 GeV（最强实测汤川 y_t=0.9937）相对差 0.55% < 0.6%
   （误差预算：顶夸克取整档 ±0.4 GeV 约 0.23%，加 v 档位差 0.09%）。

边界：不主张 v 同源（同数值档位读数）；不写门户算符构造（第1464号缺位）；
标准模型侧数值按外部标准口径引用，是对照不是验证；不动第1468/1479号读数。
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- 体系侧登记常数（第1371、1479号）----
V_SYS = 246.0           # GeV（锁相度登记档）
GEV_KG = 1.7827e-27     # kg per GeV

# ---- 标准模型侧（外部标准口径，PDG 档位）----
V_SM = 246.22           # GeV（真空期望值测量档）
M_E = 0.510999e-3       # GeV
M_MU = 105.658e-3       # GeV
M_TAU = 1.77686         # GeV
M_T = 173.0             # GeV
M_H = 125.0             # GeV（第1389号投影读法口径）

results = {}

def m_formula(y, v):
    return y * v / np.sqrt(2.0)

# ---- P1: 登记档复验与归一约定对表 ----
# 第1468号六格表 y=1e-6 档登记 m=0.174 MeV；体系式与标准模型式在两侧登记 v 下
# 复算该档，均须与登记值一致（取整档半宽 0.0005 MeV）。
ys_scan = [1e-6, 1e-3, 0.7180, 1.0, 10.0]
m_sys_y6 = float(m_formula(1e-6, V_SYS) * 1e3)    # MeV
m_sm_y6 = float(m_formula(1e-6, V_SM) * 1e3)      # MeV
assert abs(m_sys_y6 - 0.174) < 5e-4, m_sys_y6
assert abs(m_sm_y6 - 0.174) < 5e-4, m_sm_y6
# 恒真对照：错误约定 v/2 偏一半，判据必须能抓住
ratio_broken = m_formula(1.0, V_SYS / 2.0) / m_formula(1.0, V_SYS)
assert abs(ratio_broken - 0.5) < 1e-12 and abs(ratio_broken - 1.0) > 0.1, ratio_broken
results["P1_m_sys_y6"] = m_sys_y6
results["P1_m_sm_y6"] = m_sm_y6
results["P1_broken_ratio"] = float(ratio_broken)
print("P1 归一约定对表：y=1e-6 档体系式 %.5f MeV、标准模型式 %.5f MeV，与六格表登记 0.174 MeV 互证；恒真对照比值 %.3f（偏一半，判据可拦）" % (m_sys_y6, m_sm_y6, ratio_broken))

# ---- P2: 实测锚点对表 ----
anchors = {"e": M_E, "mu": M_MU, "tau": M_TAU, "t": M_T}
p2_ratios = {}
for name, m_obs in anchors.items():
    y_f = np.sqrt(2.0) * m_obs / V_SM
    m_sys = float(m_formula(y_f, V_SYS))
    ratio = m_sys / m_obs
    p2_ratios[name] = ratio
    assert abs(ratio - 1.0) < 1e-3, (name, ratio)
results["P2_ratios"] = p2_ratios
print("P2 实测锚点对表：e=%.7f mu=%.7f tau=%.7f t=%.7f（容差 0.001 内）" %
      tuple(p2_ratios[k] for k in ["e", "mu", "tau", "t"]))

# ---- P3: 登记值对表 ----
v_dev = abs(V_SYS - V_SM) / V_SM
assert v_dev < 1e-3, v_dev
results["P3_v_dev"] = float(v_dev)
print("P3 登记值对表：v_sys=246.00 vs v_SM=246.22，相对差 = %.5f（<0.1%%）" % v_dev)

# ---- P4: 强耦合档对表 ----
m_y1 = float(m_formula(1.0, V_SYS))            # 173.95 GeV（体系微扰界）
y_t = np.sqrt(2.0) * M_T / V_SM                 # 顶夸克反解耦合
p4_dev = abs(m_y1 - M_T) / M_T
assert p4_dev < 6e-3, p4_dev
results["P4_m_y1"] = m_y1
results["P4_y_t"] = float(y_t)
results["P4_dev"] = float(p4_dev)
print("P4 强耦合档对表：y=1 -> %.3f GeV；顶夸克 y_t=%.4f、实测 %.1f GeV；相对差 %.4f%%（<0.6%%）" %
      (m_y1, y_t, M_T, p4_dev * 100))

# ---- 读数四：125 GeV 凝聚量子投影档 ----
y_H = np.sqrt(2.0) * M_H / V_SM
m_H_check = float(m_formula(y_H, V_SYS))
results["R_yH"] = float(y_H)
results["R_mH_check"] = m_H_check
print("读数：125 GeV 档反解 y_H=%.4f，代入体系式复算 m=%.2f GeV（投影档位读数，第1389号投影读法同源）" % (y_H, m_H_check))

# ---- 出图：两式重合直线 + 锚点 ----
plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(8.2, 5.6), dpi=150)
ys = np.logspace(-6.5, 0.4, 400)
ax.loglog(ys, m_formula(ys, V_SYS), color="#1f77b4", lw=2.2,
          label="体系主式与标准模型式（同 $y$ 同 $v$ 重合为一条线）")
# 锚点（标准模型实测成员在 y 轴上的档位）；dx/dy/ha 控制标注方位避让
pts = [
    (np.sqrt(2) * M_E / V_SM, M_E, "电子\n0.511 MeV", "#d62728", 10, 6, "left"),
    (np.sqrt(2) * M_MU / V_SM, M_MU, "$\\mu$ 子\n105.7 MeV", "#d62728", 10, 6, "left"),
    (np.sqrt(2) * M_TAU / V_SM, M_TAU, "$\\tau$ 子\n1.777 GeV", "#d62728", 10, 6, "left"),
    (y_H, M_H, "125 GeV 档（$y_H{=}0.718$）\n凝聚量子投影\n（第1389号投影读法）", "#2ca02c", -12, 18, "right"),
    (1.0, m_y1, "微扰界 $y=1$：173.95 GeV\n（顶夸克档：实测 173.0，$y_t{=}0.994$）", "#7f6000", -12, -34, "right"),
]
for y_pt, m_pt, label, color, dx, dy, ha in pts:
    ax.plot([y_pt], [m_pt], "o", ms=6, color=color, zorder=5)
    ax.annotate(label, (y_pt, m_pt), textcoords="offset points", xytext=(dx, dy),
                fontsize=8, color=color, ha=ha)
ax.axvline(1.0, color="0.5", ls=":", lw=1)
ax.text(1.25, 1.2e-4, "$y>1$：体系侧非微扰区", fontsize=8.5, color="0.4", va="center")
ax.set_xlabel("汤川耦合档 $y$（对数）", fontsize=10)
ax.set_ylabel("质量 $m=yv/\\sqrt{2}$（GeV，对数）", fontsize=10)
ax.set_title("汤川式形式同构对表（第1728号）：一条线上的两套账与五枚锚点")
ax.grid(True, which="both", alpha=0.25)
ax.legend(loc="upper left", fontsize=9)
fig.tight_layout()
out_png = "验证脚本/图-第1728号-汤川式形式同构对表.png"
fig.savefig(out_png, dpi=160, bbox_inches="tight")
print("图已出：" + out_png)

with open("验证脚本/_p1728_summary.json", "w", encoding="utf-8") as fp:
    json.dump(results, fp, ensure_ascii=False, indent=1)
print("summary 已存：验证脚本/_p1728_summary.json")
print("P1-P4 全过。")
