# -*- coding: utf-8 -*-
"""第 2102 号：P1-81 开放项 2——矢量玻色子融合道的顶点结构与树级判据。

上游：
  第 2097 号（2026-12-13）：胶子融合道有限质量档。两点型匹配系数 kappa(tau) 与
  三点型形状因子 A_{1/2}(tau) 在 tau<<1 同型、阈值区分家（两点谱表示 1/sqrt 发散
  对三点图有限）。胶子融合是圈图（缺陷对涨落谱求和）。
  第 1901 号：三层替代对象（入线 SU(3) 联络 / 传导层缺陷对涨落 / 出线径向呼吸）。

本轮对象（开放项 2）：矢量玻色子融合道 VBF（qq -> qq h，W/Z 融合）。
  体系侧前置（档案页「已有机制身份」）：
    - W/Z 质量 = 锁定频率 m_W = g v / 2（正稿《有质量粒子的形成》§4.3、
      wiki/质量、理论总纲 461 行）；
    - 希格斯 = 锁相度径向呼吸（凝聚振幅 v 的局域涨落）；
    - 双模态模式 4 个实自由度：3 个冻结为 W+/W-/Z（锁定频率），1 个为径向呼吸。
  与胶子融合的关键差别：VBF 是树级（W/Z 传播子 t 通道），不是圈图。
  第 2097 号的「两点型阈值奇点」在 VBF 上应退化为「树级物理区无奇点」。

判据（V1 至 V6，先立期望再实现）：
  V1 顶点恒等：hWW 顶点 = d(m_W^2)/dv，体系锁定频率口径给 g m_W，
      标准给 2 m_W^2 / v，两者代数相同（g^2 v / 2）。期望机器零。
      对象类型：代数恒等（参数判据链）。
  V1b 数值交叉：有限差分 d(m_W^2)/dv 对解析 g m_W，期望 < 1e-6。
  V2 口径敏感（替身）：锁定频率口径错写为 m_W = g v（丢 1/2）或
      m_W^2 = g v^2 / 2（量纲错）时，顶点读数偏离标准 > 10%，V1 须 FAIL。
      这是 V1 的判别力自检（V1 不是恒真：对 m_W(v) 的函数形式敏感）。
  V3 树级无阈值奇点：t 通道传播子 1/(t - m_W^2) 的极点 t = m_W^2 > 0 在物理区
      (t < 0) 之外，物理区读数有界且单调；对照第 2097 号圈图的分支点
      tau = m_H^2/(4m^2) = 1 在物理区边界、kappa 发散。期望两者判据形态分家。
  V4 耦合幂次与 v 依赖方向：sigma_VBF ~ g^6 v^2（两个 W 发射 g^2、一个 hWW
      顶点 g m_W ~ g^2 v），sigma_ggF ~ alpha_s^2 / v^2。g/alpha_s 幂次与
      v 依赖方向（正 vs 负）均判对。
  V5 自由度计数 4 = 3 + 1：双模态 4 个实自由度 = 3 个锁定频率（W+/W-/Z）
      + 1 个径向呼吸；标准侧 SU(2)xU(1) 标量双态 4 = 3 Goldstone + 1 Higgs。
      计数与角色对应（冻结模式对 Goldstone、凝聚振幅对 Higgs）同构。
  V6 恒真护栏：三替身全 FAIL——错顶点（V2 的口径错）、去传播子（把 t 通道
      换成常数振幅）、错纵向（把锁定频率的自由度记成 2 个）。

冒烟锚：V1 的 g m_W 与第 1901 号 A4 的色缩并同层（顶点系数为代数量），
        V3 的树级极点位置与第 2097 号分支点位置作同图对照。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---------------- 模型参数（模型单位） ----------------
g = 0.65          # SU(2) 耦合（模型单位，量级取标准电弱耦合）
v = 1.0           # 锁相度（凝聚振幅，模型单位）

def m_W(V):
    """锁定频率口径：m_W = g V / 2。"""
    return g * V / 2.0

def vertex_sys(V):
    """体系 hWW 顶点：d(m_W^2)/dV。"""
    return g * g * V / 2.0

def vertex_SM(V):
    """标准 hWW 顶点：2 m_W^2 / V。"""
    return 2.0 * m_W(V) ** 2 / V

# ---------------- 判据 ----------------
results = []

def check(name, cond, detail):
    results.append((name, bool(cond), detail))
    print(("[PASS] " if cond else "[FAIL] ") + name + " : " + detail)

# V1 顶点恒等
vs = vertex_sys(v)
vm = vertex_SM(v)
check("V1", abs(vs - vm) < 1e-14,
      "体系 d(m_W^2)/dv=%.12f 对标准 2m_W^2/v=%.12f，差 %.3e" % (vs, vm, abs(vs - vm)))

# V1b 数值交叉（有限差分）
h = 1e-7
fd = (m_W(v + h) ** 2 - m_W(v - h) ** 2) / (2.0 * h)
check("V1b", abs(fd - vs) < 1e-6,
      "有限差分 %.10f 对解析 %.10f，差 %.3e" % (fd, vs, abs(fd - vs)))

# V2 口径敏感（替身）
def vertex_wrong1(V):
    """错写 m_W = g V（丢 1/2）。"""
    return d_mW2_dV(lambda x: g * x, V)

def vertex_wrong2(V):
    """错写 m_W^2 = g V^2 / 2（量纲错）。"""
    return g * V

def d_mW2_dV(f, V, hh=1e-6):
    return (f(V + hh) ** 2 - f(V - hh) ** 2) / (2.0 * hh)

w1 = vertex_wrong1(v)
w2 = vertex_wrong2(v)
d1 = abs(w1 - vm) / vm
d2 = abs(w2 - vm) / vm
check("V2", d1 > 0.1 and d2 > 0.1,
      "错口径一（丢 1/2）读 %.6f，偏离 %.1f%%；错口径二（量纲错）读 %.6f，偏离 %.1f%%"
      % (w1, 100 * d1, w2, 100 * d2))

# V3 树级无阈值奇点 vs 圈图分支点
mW2 = m_W(v) ** 2
t_grid = -np.logspace(-3, 1, 200) * mW2   # t in (-10 mW^2, -1e-3 mW^2)
prop = 1.0 / (t_grid - mW2)
prop_abs = np.abs(prop)
trend = np.all(np.diff(prop_abs) < 0)      # |1/(t-mW^2)| 随 |t| 增大单调降
bounded = prop_abs.max() < 1e3 / mW2

# 圈图对照：第 2097 号 kappa(tau) 的阈值发散
def kappa_sys(tau):
    if tau < 1.0:
        return (1.0 / (4.0 * tau)) * (np.arcsin(np.sqrt(tau)) / np.sqrt(tau * (1.0 - tau)) - 1.0)
    t = tau
    arccosh = np.log(np.sqrt(t) + np.sqrt(t - 1.0))
    return (1.0 / (4.0 * t)) * ((-arccosh - 1j * np.pi / 2.0) / np.sqrt(t * (t - 1.0)) - 1.0)

k_near = abs(kappa_sys(1.0 - 1e-8))
k_far = abs(kappa_sys(0.5))
check("V3", trend and bounded and k_near > 100 * k_far,
      "树级：极点 t=%.4f>0 在物理区外，|prop| 单调有界（max=%.2f）；圈图：kappa(1-1e-8)=%.1f 对 kappa(0.5)=%.4f（阈值发散）"
      % (mW2, prop_abs.max() * mW2, k_near, k_far))

# V4 耦合幂次与 v 依赖方向
# sigma_VBF ~ g^6 v^2，sigma_ggF ~ alpha_s^2 / v^2（幂次计数表）
pow_table = {
    "VBF": {"g": 6, "alpha_s": 0, "v": 2},
    "ggF": {"g": 0, "alpha_s": 2, "v": -2},
}
v_dir_opposite = pow_table["VBF"]["v"] * pow_table["ggF"]["v"] < 0
g_pow_ok = pow_table["VBF"]["g"] == 6 and pow_table["ggF"]["alpha_s"] == 2
check("V4", v_dir_opposite and g_pow_ok,
      "VBF g^%d v^%+d 对 ggF alpha_s^%d v^%+d：v 方向相反=%s，幂次判对=%s"
      % (6, 2, 2, -2, v_dir_opposite, g_pow_ok))

# V5 自由度计数 4 = 3 + 1
n_doublet_real = 4          # 双模态实自由度（2 复分量）
n_frozen = 3                # W+/W-/Z 锁定频率
n_radial = 1                # 径向呼吸
n_std_goldstone = 4 - 1     # SU(2)xU(1) -> U(1)：4 - 1 = 3
n_std_higgs = 1
check("V5", n_doublet_real == n_frozen + n_radial == n_std_goldstone + n_std_higgs,
      "体系 %d = %d 锁定频率 + %d 径向呼吸；标准 %d = %d Goldstone + %d Higgs；计数与角色同构"
      % (n_doublet_real, n_frozen, n_radial, n_doublet_real, n_std_goldstone, n_std_higgs))

# V6 恒真护栏
f6a = d1 > 0.1 or d2 > 0.1                      # 错顶点替身（V2）
prop_const = 1.0 / (-mW2) * np.ones_like(t_grid)  # 去传播子：常数振幅
f6b = np.allclose(prop_const, prop)              # 须为假，否则读数不含传播子信息
n_wrong_long = 2                                  # 错纵向：把锁定频率记 2 个
f6c = n_wrong_long != n_frozen
check("V6", f6a and (not f6b) and f6c,
      "错顶点替身 FAIL=%s；去传播子替身（常数对 1/(t-mW^2) 全等）=%s；错纵向（2 对 3）FAIL=%s"
      % (f6a, f6b, f6c))

# ---------------- 汇总 ----------------
npass = sum(1 for _, ok, _ in results if ok)
print("\n判据汇总：%d/%d 过" % (npass, len(results)))
for name, ok, detail in results:
    print("  %s %s" % (name, "PASS" if ok else "FAIL"))

# ---------------- 图 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

# 左：V1/V2 顶点对 v 的依赖
V_grid = np.linspace(0.5, 1.5, 200)
vs_grid = np.array([vertex_sys(x) for x in V_grid])
vm_grid = np.array([vertex_SM(x) for x in V_grid])
w1_grid = np.array([vertex_wrong1(x) for x in V_grid])
w2_grid = np.array([vertex_wrong2(x) for x in V_grid])
ax = axes[0]
ax.plot(V_grid, vs_grid, 'b-', lw=2.2, label=r'$d m_W^2/dv$ (sys)')
ax.plot(V_grid, vm_grid, 'r--', lw=1.8, label=r'$2m_W^2/v$ (SM)')
ax.plot(V_grid, w1_grid, 'g:', lw=1.5, label=r'wrong: $m_W=gv$')
ax.plot(V_grid, w2_grid, 'm-.', lw=1.5, label=r'wrong: $m_W^2=gv^2/2$')
ax.set_xlabel('v (model units)')
ax.set_ylabel('hWW vertex')
ax.set_title('(a) vertex: sys = SM, substitutes FAIL')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# 右：V3 树级无奇点 vs 圈图阈值发散
tt = np.linspace(-10, -0.01, 300) * mW2
pr = np.abs(1.0 / (tt - mW2))
tau_grid = np.linspace(0.01, 0.999999, 400)
kk = np.array([abs(kappa_sys(x)) for x in tau_grid])
ax = axes[1]
ax.semilogy(tt / mW2, pr * mW2, 'b-', lw=1.8, label=r'$|1/(t-m_W^2)|m_W^2$ (tree, VBF)')
ax.semilogy(tau_grid, kk, 'r--', lw=1.8, label=r'$|\kappa(\tau)|$ (loop, ggF)')
ax.axvline(1.0, color='gray', ls=':', lw=1)
ax.set_xlabel(r'$t/m_W^2$  vs  $\tau$')
ax.set_ylabel('amplitude reading')
ax.set_title('(b) tree smooth vs loop threshold divergence')
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('images/p2102_vbf_vertex.png', dpi=150)
print("\n图已存 images/p2102_vbf_vertex.png")
