"""第1739号：升格门乙——径向呼吸模式凝聚量子正面定值通道穷举与投影链闭合（对表线后续）

理论期望（先立后算）：
1. H1 双向换算互证：质量式 m_H = sqrt(2*lambda)*v 两侧互推——标准模型侧
   (lambda_SM=0.129, v_SM=246.22) -> m_H；体系侧 (m_H=125 登记档, v_sys=246) -> lambda。
   两侧 lambda 同域（容差 1%：m_H 取整档 ±0.5 GeV 传播 0.8% + v 档位差 0.09%）。
   恒真对照：lambda 输入改 2 倍，m_H 偏 sqrt2 倍，判据可拦。
2. H2 频率与波长链：omega_H = m_H*c^2/hbar 对照《有质量粒子的形成》§4.4 登记
   1.9e26 rad/s（容差 0.5%，登记精度）；lambda_H = hbar/(m_H*c) 除以 xi 登记值
   对照第1389号 L 系下界 1.449e-5（容差 0.1%）。
3. H3 档位对表：y_H = sqrt2*m_H/v 两侧各算，与第1728号读数 y_H=0.7180 互证（v 档位差内）。
4. H4 等价条件登记（读数型）：lambda = mu^2/v 的反解等价性——mu^2 数值需求
   = lambda*v^2，lambda 定值等价于锚定能密度 mu^2 定值（单参数等价变换）。

判语预形：四候选定值通道（平衡动力学反解/格点凝聚势曲率/比例结构/结构恒等）
纸笔穷举判读，全部无独立定值载体——lambda 正面定值缺位为结构结论（与第1393号
f_neu 通道穷举同型）；投影链数值自洽闭合（本轮判据）。开放问题 P1-80 升格门乙状态更新。
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- 常数 ----
HBAR = 1.054571817e-34       # J*s
CLIGHT = 2.99792458e8        # m/s
GEV_J = 1.602176634e-10      # J per GeV
GEV_KG = 1.7827e-27          # kg per GeV (体系登记口径)
XI = 1.0891533859620794e-13  # m（第1391号登记全精度）
V_SYS = 246.0                # GeV（体系登记档）
V_SM = 246.22                # GeV（标准模型侧）
M_H_REG = 125.0              # GeV（第1389号投影读法口径）
M_H_SM = 125.09              # GeV（标准模型侧测量档）
LAMBDA_SM = 0.129            # 标准模型侧希格斯自耦合（三位有效）

results = {}

def m_of_lambda(lam, v):
    return np.sqrt(2.0 * lam) * v

# ---- H1: 双向换算互证 ----
m_fwd = float(m_of_lambda(LAMBDA_SM, V_SM))           # SM 侧 forward
lam_sys = M_H_REG**2 / (2.0 * V_SYS**2)               # 体系侧 inverse（投影档）
lam_sm = M_H_SM**2 / (2.0 * V_SM**2)                  # SM 侧 inverse
assert abs(m_fwd - M_H_SM) / M_H_SM < 5e-3, m_fwd     # 容差 0.5%：lambda 三位有效
assert abs(lam_sys - lam_sm) / lam_sm < 1e-2, (lam_sys, lam_sm)
# 恒真对照：lambda 改 2 倍，m_H 偏 sqrt2
broken = float(m_of_lambda(LAMBDA_SM * 2.0, V_SM) / m_fwd)
assert abs(broken - np.sqrt(2.0)) < 1e-9, broken
results["H1_m_fwd"] = m_fwd
results["H1_lambda_sys"] = float(lam_sys)
results["H1_lambda_sm"] = float(lam_sm)
results["H1_broken_ratio"] = broken
print("H1 双向换算：SM forward m=%.2f GeV（对照 %.2f）；体系 inverse lambda=%.5f，SM inverse lambda=%.5f，同域（差 %.2f%%）；恒真对照比值 %.4f" %
      (m_fwd, M_H_SM, lam_sys, lam_sm, abs(lam_sys - lam_sm) / lam_sm * 100, broken))

# ---- H2: 频率与波长链 ----
m_kg = M_H_REG * GEV_KG
omega_H = M_H_REG * GEV_J / HBAR                       # rad/s
lam_H = HBAR / (m_kg * CLIGHT)                         # m
ratio = lam_H / XI
assert abs(omega_H - 1.9e26) / 1.9e26 < 5e-3, omega_H
assert abs(ratio - 1.449e-5) / 1.449e-5 < 1e-3, ratio
results["H2_omega_H"] = float(omega_H)
results["H2_lambda_H"] = float(lam_H)
results["H2_ratio"] = float(ratio)
print("H2 频率与波长链：omega_H=%.3e rad/s（对照 1.9e26）；lambda_H=%.4e m，lambda_H/xi=%.4e（对照第1389号下界 1.449e-5）" %
      (omega_H, lam_H, ratio))

# ---- H3: 档位对表 ----
y_sys = np.sqrt(2.0) * M_H_REG / V_SYS
y_sm = np.sqrt(2.0) * M_H_SM / V_SM
assert abs(y_sm - 0.7180) < 5e-4, y_sm                 # 第1728号读数
assert abs(y_sys - y_sm) / y_sm < 1e-3, y_sys
results["H3_y_sys"] = float(y_sys)
results["H3_y_sm"] = float(y_sm)
print("H3 档位对表：y_H（体系档）=%.4f、y_H（SM 档）=%.4f，与第1728号 0.7180 互证" % (y_sys, y_sm))

# ---- H4: 等价条件登记（读数） ----
mu2 = lam_sys * V_SYS**2                               # GeV^2
results["H4_mu2"] = float(mu2)
results["H4_mu"] = float(np.sqrt(mu2))
print("H4 等价条件：lambda=%.5f <-> mu^2=%.3e GeV^2（sqrt(mu^2)=%.1f GeV）；lambda 定值等价于锚定能密度定值" %
      (lam_sys, mu2, np.sqrt(mu2)))

# ---- 出图：lambda-m_H 直线（lambda 未定值前 m_H 沿线浮动） ----
plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=150)
lams = np.linspace(0.02, 0.6, 400)
ax.plot(lams, m_of_lambda(lams, V_SYS), color="#1f77b4", lw=2.2,
        label="$m_H=\\sqrt{2\\lambda}\\,v$（体系档 $v=246$）")
ax.plot(lams, m_of_lambda(lams, V_SM), color="#1f77b4", lw=1.0, ls="--",
        label="标准模型档 $v=246.22$（差 $0.09\\%$，目视重合）")
ax.plot([LAMBDA_SM], [M_H_SM], "o", ms=7, color="#d62728", zorder=5)
ax.annotate("标准模型侧 $(\\lambda_{SM}{=}0.129,\\ 125.09\\,$GeV$)$", (LAMBDA_SM, M_H_SM),
            textcoords="offset points", xytext=(12, -14), fontsize=8.5, color="#d62728")
ax.plot([LAMBDA_SM * 2], [m_of_lambda(LAMBDA_SM * 2, V_SYS)], "x", ms=8, color="0.4", zorder=5)
ax.annotate("恒真对照：$\\lambda\\to2\\lambda$ 给 $\\sqrt{2}$ 倍质量（判据可拦）",
            (LAMBDA_SM * 2, m_of_lambda(LAMBDA_SM * 2, V_SYS)),
            textcoords="offset points", xytext=(-10, 10), fontsize=8.5, color="0.4", ha="right")
ax.axhline(M_H_REG, color="#2ca02c", ls=":", lw=1)
ax.text(0.03, 132, "125 GeV 登记档（第1389号投影读法口径）", fontsize=8.5, color="#2ca02c")
ax.set_xlabel("闭合代价 $\\lambda$（无量纲自耦合档）", fontsize=10)
ax.set_ylabel("凝聚量子质量 $m_H$（GeV）", fontsize=10)
ax.set_title("径向呼吸正面定值轮（第1739号）：$\\lambda$ 未定值前 $m_H$ 沿线浮动——升格门乙的图形表述")
ax.grid(True, alpha=0.3)
ax.legend(loc="lower right", fontsize=9)
out_png = "验证脚本/图-第1739号-径向呼吸正面定值轮.png"
fig.savefig(out_png, dpi=160, bbox_inches="tight")
print("图已出：" + out_png)

with open("验证脚本/_p1739_summary.json", "w", encoding="utf-8") as fp:
    json.dump(results, fp, ensure_ascii=False, indent=1)
print("summary 已存：验证脚本/_p1739_summary.json")
print("H1-H3 全过，H4 读数登记。")
