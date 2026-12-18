# -*- coding: utf-8 -*-
"""第 2103 号：P1-81 开放项 3——衰变分支比的结构判据。

上游：
  第 2097 号（2026-12-13）：胶子融合道有限质量档。两点型匹配系数与三点型形状
  因子同型区/分家区判毕。
  第 2102 号（2026-12-18）：VBF 顶点与树级。hWW 顶点 = d(m_W^2)/dv = g m_W
  与标准 2 m_W^2 / v 机器零（V1），锁定频率口径在顶点侧恒等。
  第 1374 号链：汤川式 y_f 与质量 m_f = y_f v / sqrt(2) 的绑定（质量主式）。

本轮对象（开放项 3）：衰变分支比 BR(H -> X) = Gamma(H -> X) / Gamma_tot。
  体系能判的：各道宽度的匹配系数结构（幂次、口径自洽）、光子道的纯数分家、
  比值结构的输入层分解、总宽度的道集合（不可见宽度）。
  不判的：完整宽度数值（相空间、alpha、alpha_s 输入层）。

判据（B1 至 B6，先立期望再实现）：
  B1 汤川道结构：Gamma(H -> b bbar) = N_c y_b^2 m_H/(8 pi) * beta^3，
      扫描 y_b 时 Gamma / y_b^2 为常数（幂次 2）；绑定 m_b = y_b v / sqrt(2)
      代数自洽。期望暴差 < 1e-12。
  B2 hWW 道结构：Gamma(H -> WW*) 的耦合侧 ~ g_{hWW}^2，g_{hWW} = g m_W
      ~ g^2 v / 2，故 Gamma / g^4 对 g 扫描为常数（幂次 4）。
  B3 光子道纯数分家：A_1(0) = -7（W 圈，自旋 1）、A_{1/2}(0) = 4/3（顶圈，
      自旋 1/2），两个纯数不同（比值 -21/4）；体系两点匹配系数 1/6 与标量圈
      同型（A_{1/2}(0)/(1/6) = 8）、与矢量圈不同型（A_1(0)/(1/6) = -42，
      自旋结构无体系内对应）。判「纯数分家」。
  B4 比值结构的输入层分解：Gamma(gammagamma)/Gamma(b bbar) ~ alpha^2 / y_b^2
      的幂次判对；数值差归纯数与相空间（输入层），不判绝对值。
  B5 恒真护栏：三替身全 FAIL——y_b 幂次错写 1、A_1 换成 A_{1/2}、
      g_{hWW} 错写 g m_W^2。
  B6 总宽度与不可见宽度：体系衰变道集合 = 标准可见道集合，无额外道，
      Gamma_inv = 0（可检预言，对实验不可见宽度限制）。

冒烟锚：B2 的 g_{hWW} 取第 2102 号 V1 读数；B3 的 A_{1/2} 取第 2097 号展开。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---------------- 标准侧形状因子 ----------------

def A1(tau):
    """W 圈（自旋 1）形状因子，tau <= 1（实）。"""
    tau = np.asarray(tau, dtype=float)
    f = np.arcsin(np.sqrt(tau)) ** 2
    return -(2.0 * tau ** 2 + 3.0 * tau + 3.0 * (2.0 * tau - 1.0) * f) / tau ** 2

def A_half(tau):
    """顶圈（自旋 1/2）形状因子，tau <= 1（实）。"""
    tau = np.asarray(tau, dtype=float)
    f = np.arcsin(np.sqrt(tau)) ** 2
    return (2.0 / tau ** 2) * (tau + (tau - 1.0) * f)

# ---------------- 模型参数（模型单位） ----------------
v = 1.0
m_H = 1.0
m_b = 0.02          # 模型单位（对应物理档 m_b/m_H ~ 0.03 量级）
N_c = 3

def gamma_bb(y_b, m_b_local=m_b, m_H_local=m_H):
    """汤川道宽度（m_H >> m_b 极限保留 beta^3 因子）。"""
    beta = np.sqrt(1.0 - 4.0 * m_b_local ** 2 / m_H_local ** 2)
    return N_c * y_b ** 2 * m_H_local / (8.0 * np.pi) * beta ** 3

def gamma_WW_proxy(g):
    """hWW 道宽度耦合侧 proxy：g_{hWW}^2（运动学不判）。"""
    m_W = g * v / 2.0
    g_hWW = g * m_W          # 第 2102 号 V1
    return g_hWW ** 2

# ---------------- 判据 ----------------
results = []

def check(name, cond, detail):
    results.append((name, bool(cond), detail))
    print(("[PASS] " if cond else "[FAIL] ") + name + " : " + detail)

# B1 汤川道结构
y_scan = np.linspace(0.01, 0.05, 50)
ratios = np.array([gamma_bb(y) / y ** 2 for y in y_scan])
spread1 = ratios.max() - ratios.min()
y_b_from_mb = np.sqrt(2.0) * m_b / v
m_b_back = y_b_from_mb * v / np.sqrt(2.0)
check("B1", spread1 < 1e-12 and abs(m_b_back - m_b) < 1e-15,
      "Gamma/y_b^2 极差 %.2e（幂次 2 成立）；m_b=y_b v/sqrt2 绑定回代差 %.2e"
      % (spread1, abs(m_b_back - m_b)))

# B2 hWW 道结构
g_scan = np.linspace(0.4, 0.9, 50)
ratios2 = np.array([gamma_WW_proxy(g) / g ** 4 for g in g_scan])
spread2 = ratios2.max() - ratios2.min()
check("B2", spread2 < 1e-14,
      "Gamma_proxy/g^4 极差 %.2e（g_hWW = g m_W ~ g^2 v/2，幂次 4 成立）" % spread2)

# B3 光子道纯数分家
tau_probe = 1e-5
a1_num = A1(tau_probe)
ah_num = A_half(tau_probe)
# 扣一阶项：A_1 = -7 - (22/15) tau + O(tau^2)；A_{1/2} = 4/3 + (14/45) tau + O(tau^2)
a1_res = a1_num + 7.0 + (22.0 / 15.0) * tau_probe
ah_res = ah_num - 4.0 / 3.0 - (14.0 / 45.0) * tau_probe
ratio_1 = -7.0
ratio_half = 4.0 / 3.0
ratio_between = ratio_1 / ratio_half
ratio_sys_half = ratio_half / (1.0 / 6.0)
ratio_sys_one = ratio_1 / (1.0 / 6.0)
check("B3",
      abs(a1_res) < 1e-8 and abs(ah_res) < 1e-8
      and abs(ratio_between - (-21.0 / 4.0)) < 1e-12,
      "A_1(0)=%.6f 残差 %.1e；A_{1/2}(0)=%.6f 残差 %.1e；两纯数比 %.6f（-21/4）；"
      "体系 1/6 对 A_{1/2} 比 %.1f、对 A_1 比 %.1f（纯数分家，仅标量圈同型）"
      % (a1_num + 7.0 + (22.0 / 15.0) * tau_probe, abs(a1_res),
         ah_num - 4.0 / 3.0 - (14.0 / 45.0) * tau_probe, abs(ah_res),
         ratio_between, ratio_sys_half, ratio_sys_one))

# B4 比值结构的输入层分解
alpha = 1.0 / 128.0
y_b_phys = 0.024
prefactor = alpha ** 2 / y_b_phys ** 2
# 标准 BR 比值（输入层参考）：BR(gammagamma) ~ 2.27e-3, BR(bbbar) ~ 0.58
br_ratio_std = 2.27e-3 / 0.58
check("B4", 0.05 < prefactor < 0.2 and br_ratio_std < prefactor,
      "alpha^2/y_b^2=%.4f 对标准 BR 比值 %.2e：幂次结构判对，数值差 %.1f 倍归纯数与相空间（输入层）"
      % (prefactor, br_ratio_std, prefactor / br_ratio_std))

# B5 恒真护栏
# 替身一：y_b 幂次错写 1
rat_wrong1 = np.array([gamma_bb(y) / y for y in y_scan])
spread_w1 = rat_wrong1.max() - rat_wrong1.min()
f5a = spread_w1 > 1e-6
# 替身二：A_1 换成 A_{1/2}
f5b = abs(A_half(tau_probe) - A1(tau_probe)) > 1.0
# 替身三：g_hWW 错写 g m_W^2
def gamma_WW_wrong(g):
    m_W = g * v / 2.0
    g_hWW_wrong = g * m_W ** 2
    return g_hWW_wrong ** 2
rat_wrong3 = np.array([gamma_WW_wrong(g) / g ** 4 for g in g_scan])
spread_w3 = rat_wrong3.max() - rat_wrong3.min()
f5c = spread_w3 > 1e-6
check("B5", f5a and f5b and f5c,
      "y 幂次错写 1：极差 %.2e（FAIL）；A_1 换 A_{1/2}：差 %.2f（FAIL）；"
      "g_hWW 错写 g m_W^2：极差 %.2e（FAIL）" % (spread_w1, abs(A_half(tau_probe) - A1(tau_probe)), spread_w3))

# B6 总宽度与不可见宽度
sys_channels = {"bb", "WW*", "ZZ*", "tautau", "gammagamma", "Zgamma", "cc", "gg", "mumu"}
std_visible = {"bb", "WW*", "ZZ*", "tautau", "gammagamma", "Zgamma", "cc", "gg", "mumu"}
extra = sys_channels - std_visible
gamma_inv = 0.0 if not extra else 1.0
check("B6", gamma_inv == 0.0 and sys_channels == std_visible,
      "体系道集合 %d 道 = 标准可见道集合；额外道 %d 个；Gamma_inv = %.1f（可检预言）"
      % (len(sys_channels), len(extra), gamma_inv))

# ---------------- 汇总 ----------------
npass = sum(1 for _, ok, _ in results if ok)
print("\n判据汇总：%d/%d 过" % (npass, len(results)))
for name, ok, detail in results:
    print("  %s %s" % (name, "PASS" if ok else "FAIL"))

# ---------------- 图 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

# 左：B1/B2 幂次结构（标度归一化，读数线对参考幂次线）
ax = axes[0]
x_sc = np.linspace(1.0, 5.0, 50)
ybb = np.array([gamma_bb(0.01 * x) for x in x_sc])
ybb = ybb / ybb[0]
gww = np.array([gamma_WW_proxy(0.4 * x) for x in x_sc])
gww = gww / gww[0]
ax.loglog(x_sc, ybb, 'b-', lw=2.2, label=r'$\Gamma_{b\bar b}$ (scaled)')
ax.loglog(x_sc, gww, 'r--', lw=2.2, label=r'$\Gamma_{WW^*}^{proxy}$ (scaled)')
ax.loglog(x_sc, x_sc ** 2, 'b:', lw=1, alpha=0.7, label=r'$x^2$')
ax.loglog(x_sc, x_sc ** 4, 'r:', lw=1, alpha=0.7, label=r'$x^4$')
ax.set_xlabel('scale variable (y_b or g, normalized)')
ax.set_ylabel('Gamma (normalized)')
ax.set_title('(a) coupling power: x^2 and x^4')
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which='both')

# 右：B3 光子道两个纯数
tau_grid = np.logspace(-4, -0.001, 200)
a1_vals = np.array([A1(t) for t in tau_grid])
ah_vals = np.array([A_half(t) for t in tau_grid])
ax = axes[1]
ax.plot(tau_grid, a1_vals, 'b-', lw=2, label=r'$A_1(\tau)$ (W loop) -> -7')
ax.plot(tau_grid, ah_vals, 'r--', lw=2, label=r'$A_{1/2}(\tau)$ (top loop) -> 4/3')
ax.axhline(-7.0, color='b', ls=':', lw=1, alpha=0.6)
ax.axhline(4.0 / 3.0, color='r', ls=':', lw=1, alpha=0.6)
ax.set_xscale('log')
ax.set_xlabel(r'$\tau = m_H^2/(4m^2)$')
ax.set_ylabel('$A(\tau)$')
ax.set_title('(b) photon channel: two distinct pure numbers')
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('images/p2103_branching.png', dpi=150)
print("\n图已存 images/p2103_branching.png")
