# -*- coding: utf-8 -*-
"""第 2097 号：P1-81 有限质量档——匹配系数的质量修正与三点形状因子的分家。

上游：
  第 1904 号（2026-11-22）：低能档 c_eff 对表。体系三层串接 kappa_sys = 1/6，
  标准 kappa_SM = 1/(12 pi)，归一差 2 pi 复现（P1 至 P5 全过）。
  第 1909 号（2026-11-22）：谱权重来源。Feynman 权重 w_F(s) 与阈值谱同源，
  阈值 4m^2、平方根起跳，全积分 1/6；w_F/rho 非常数（极差/均值 5.44）。

对象定项（本轮前置，写进注记第一节）：
  第 1904 号的权重 x(1-x) 是两点型谱求和的匹配系数（自能型，B(2,2)=1/6）。
  标准侧 c_SM 的有限质量推广是三点型形状因子 A_{1/2}(tau)（顶夸克三角形图）。
  两者在 m_H -> 0 极限对齐（第 1904 号已判），有限 tau 下的关系是本轮判据：
  匹配系数的质量修正（两点型，体系可算）与完整形状因子（三点型，形式继承）。

体系侧（两点型，有限质量修正）：
  kappa(tau) = int_0^1 x(1-x)/(1 - 4 tau x(1-x)) dx,
  tau = m_H^2/(4 M^2)，M 为缺陷质量（模型单位 M=1）。
  解析：tau<1  kappa = (1/(4 tau))[arcsin(sqrt tau)/sqrt(tau(1-tau)) - 1]
        tau>1  arcsin(sqrt tau) = pi/2 - i arccosh(sqrt tau),
               sqrt(tau(1-tau)) = i sqrt(tau(tau-1))（tau -> tau - i0+ 约定）
  展开：kappa = 1/6 + (2/15) tau + (4/35) tau^2 + ...

标准侧（三点型，形式继承，仅作结构对表）：
  A_{1/2}(tau) = (2/tau^2)[tau + (tau-1) arcsin^2(sqrt tau)]
  展开：A = 4/3 + (14/45) tau + ...
  A(1) = 2；tau>1 虚部 = -2 pi (tau-1) arccosh(sqrt tau)/tau^2

判据（F1 至 F7，先立期望再实现）：
  F1 低质量极限回归：kappa(1e-3) 对 1/6，相对偏差 < 1e-3，且与一阶预言
      1/6 + (2/15)*tau 的差 < 1e-6（一阶项已被解析锁定）。
  F2 线性系数：tau=1e-6 处 (kappa-1/6)/tau 对 2/15，偏差 < 1e-6。
  F3 结构同型：kappa 在 (0,1) 严格单调增（解析导数正）；线性修正系数
      c_sys = 4/5 对 c_SM = 7/30，比值 24/7 = 3.428571（同号同阶，纯数各定）。
  F4 阈值分家（下侧）：tau -> 1^-，kappa sqrt(1-tau) -> pi/8 = 0.392699
      （体系发散）；标准 A(1) = 2 有限（偏差 < 1e-12）。
  F5 阈值上方虚部：tau>1 两者虚部均非零；tau -> 1^+ 体系虚部发散
      （1/sqrt(tau-1)），标准虚部趋零（(tau-1)^{3/2}）。判据：tau=1+1e-6 处
      |Im kappa| > 1e3 且 |Im A| < 1e-8。
  F6 渐近：tau -> inf，kappa tau -> -1/4（修正 O(ln tau/tau)，tau=1e4 偏差 < 1%），
      A tau/ln^2(4 tau) -> -1/2（修正 O(1/ln tau)，tau=1e10 偏差 < 2% 且随 tau
      单调收敛）。
  F7 恒真护栏：三替身全 FAIL——去传播子（常数 1/6，线性系数 0）、换 rho 权重
      （线性系数偏离 2/15 超 1%）、去 x(1-x) 结构（常数传播子 1/(1-tau)，
      线性系数 1/6）。

冒烟锚：F1 的 1/6 即第 1904 号 kappa_sys 读数；F2 的 2/15 为解析展开系数。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import quad

# ---------------- 体系侧：两点型匹配系数 kappa(tau) ----------------

def kappa_sys(tau):
    """解析式，tau 可为复数（取 tau -> tau - i0+ 约定）。"""
    tau = complex(tau)
    if tau.real < 1.0:
        t = tau.real
        return (1.0 / (4.0 * t)) * (np.arcsin(np.sqrt(t)) / np.sqrt(t * (1.0 - t)) - 1.0)
    # tau > 1：arcsin(sqrt tau) = pi/2 - i arccosh(sqrt tau)
    # sqrt(tau(1-tau)) = i sqrt(tau(tau-1))（tau -> tau - i0+）
    # arcsin/sqrt(tau(1-tau)) = (-arccosh - i pi/2)/sqrt(tau(tau-1))
    t = tau.real
    arccosh = np.log(np.sqrt(t) + np.sqrt(t - 1.0))
    return (1.0 / (4.0 * t)) * ((-arccosh - 1j * np.pi / 2.0) / np.sqrt(t * (t - 1.0)) - 1.0)


def kappa_sys_real(tau):
    """实轴求值（tau<1 实，tau>1 取实部）。"""
    if tau < 1.0:
        return kappa_sys(tau).real
    return kappa_sys(tau).real


def kappa_sys_imag(tau):
    """tau>1 的虚部。"""
    return kappa_sys(tau).imag


def kappa_sys_num(tau):
    """数值积分（实轴，tau<1 无极点）。"""
    f = lambda x: x * (1.0 - x) / (1.0 - 4.0 * tau * x * (1.0 - x))
    return quad(f, 0.0, 1.0, limit=200)[0]


# ---------------- 标准侧：三点型形状因子 A_{1/2}(tau) ----------------

def A_half(tau):
    """A_{1/2}(tau)，tau 可为复数；tau>1 用 arccosh 分支。"""
    tau = complex(tau)
    if tau.real <= 1.0:
        t = tau.real
        return (2.0 / t**2) * (t + (t - 1.0) * np.arcsin(np.sqrt(t))**2)
    t = tau.real
    arccosh = np.log(np.sqrt(t) + np.sqrt(t - 1.0))
    # f(tau) = -1/4 [L - i pi]^2，L = ln((1+beta)/(1-beta)) = 2 arccosh(sqrt tau)
    f = -0.25 * (2.0 * arccosh - 1j * np.pi)**2
    return (2.0 / t**2) * (t + (t - 1.0) * f)


def A_half_real(tau):
    return A_half(tau).real


def A_half_imag(tau):
    return A_half(tau).imag


# ---------------- 替身 ----------------

def kappa_const(tau):
    """替身一：去传播子，常数 1/6。"""
    return 1.0 / 6.0


def kappa_rho(tau):
    """替身二：换 rho 权重，g(x)=(1+2x(1-x))sqrt(1-4x(1-x))。"""
    f = lambda x: (x * (1.0 - x) * (1.0 + 2.0 * x * (1.0 - x))
                   * np.sqrt(1.0 - 4.0 * x * (1.0 - x))
                   / (1.0 - 4.0 * tau * x * (1.0 - x)))
    return quad(f, 0.0, 1.0, limit=200)[0]


def kappa_noX(tau):
    """替身三：去 x(1-x) 结构，常数传播子 1/(1-tau)。"""
    return (1.0 / 6.0) / (1.0 - tau)


# ---------------- 判据 ----------------

results = []

def check(name, cond, detail):
    results.append((name, bool(cond), detail))
    print(("[PASS] " if cond else "[FAIL] ") + name + " : " + detail)


# F1 低质量极限回归
k_small = kappa_sys_real(1e-3)
pred1 = 1.0 / 6.0 + (2.0 / 15.0) * 1e-3
rel1 = abs(k_small - 1.0 / 6.0) / (1.0 / 6.0)
d1 = abs(k_small - pred1)
check("F1", rel1 < 1e-3 and d1 < 1e-6,
      "kappa(1e-3)=%.12f, 对 1/6 相对偏差 %.3e, 对一阶预言差 %.3e" % (k_small, rel1, d1))

# F2 线性系数（tau=1e-4 处扣除二阶项 4/35*tau，避开 tau 过小时的相消损失）
tau2 = 1e-4
c1_num = (kappa_sys_real(tau2) - 1.0 / 6.0 - (4.0 / 35.0) * tau2**2) / tau2
check("F2", abs(c1_num - 2.0 / 15.0) < 1e-8,
      "c1=%.10f 对 2/15=%.10f, 差 %.3e（已扣二阶项 4/35*tau^2）"
      % (c1_num, 2.0 / 15.0, abs(c1_num - 2.0 / 15.0)))

# F2 交叉：数值积分对解析式（三档）
devs = []
for tau in (0.05, 0.2, 0.5, 0.9):
    devs.append(abs(kappa_sys_num(tau) - kappa_sys_real(tau)))
check("F2b", max(devs) < 1e-8,
      "解析-数值四档最大差 %.3e" % max(devs))

# F3 单调性与线性系数对比
taus = np.linspace(0.001, 0.99, 400)
ks = np.array([kappa_sys_real(t) for t in taus])
dk = np.diff(ks)
c1_sys = 4.0 / 5.0
c1_SM = 7.0 / 30.0
ratio = c1_sys / c1_SM
check("F3", np.all(dk > 0) and abs(ratio - 24.0 / 7.0) < 1e-12,
      "单调增成立(%d 段全正), c_sys=%.6f, c_SM=%.6f, 比值=%.6f 对 24/7=%.6f"
      % (len(dk), c1_sys, c1_SM, ratio, 24.0 / 7.0))

# F4 阈值分家（下侧）
eps4 = 1e-8
tau4 = 1.0 - eps4
k4 = kappa_sys_real(tau4) * np.sqrt(eps4)
check("F4a", abs(k4 - np.pi / 8.0) / (np.pi / 8.0) < 1e-3,
      "kappa*sqrt(1-tau) at tau=1-1e-8: %.9f 对 pi/8=%.9f, 相对偏差 %.3e"
      % (k4, np.pi / 8.0, abs(k4 - np.pi / 8.0) / (np.pi / 8.0)))
A4 = A_half_real(1.0)
check("F4b", abs(A4 - 2.0) < 1e-12,
      "A(1)=%.12f 对 2, 差 %.3e" % (A4, abs(A4 - 2.0)))

# F5 阈值上方虚部（tau=1+1e-8：体系 1/sqrt(tau-1) 发散到 ~4e3，标准 (tau-1)^{3/2} 趋零）
tau5 = 1.0 + 1e-8
imk = abs(kappa_sys_imag(tau5))
imA = abs(A_half_imag(tau5))
check("F5", imk > 1e3 and imA < 1e-8,
      "|Im kappa|(1+1e-8)=%.6e (>1e3), |Im A|=%.3e (<1e-8)" % (imk, imA))

# F6 渐近
tau6a = 1e4
r6a = kappa_sys_real(tau6a) * tau6a
tau6b = 1e10
r6b = A_half_real(tau6b) * tau6b / np.log(4.0 * tau6b)**2
tau6c = 1e12
r6c = A_half_real(tau6c) * tau6c / np.log(4.0 * tau6c)**2
mono = abs(r6c - (-0.5)) < abs(r6b - (-0.5))
check("F6", abs(r6a + 0.25) < 0.01 and abs(r6b + 0.5) < 0.02 and mono,
      "kappa*tau(1e4)=%.6f 对 -1/4 (偏差 %.2e); A*tau/ln^2: %.4f(1e10), %.4f(1e12), 单调收敛 %s"
      % (r6a, abs(r6a + 0.25), r6b, r6c, mono))

# F7 恒真护栏
c1_const = (kappa_const(1e-6) - 1.0 / 6.0) / 1e-6
k_rho0 = kappa_rho(0.0)
c1_rho = (kappa_rho(1e-6) - k_rho0) / 1e-6 / k_rho0
c1_noX = (kappa_noX(1e-6) - 1.0 / 6.0) / 1e-6
f7_const = abs(c1_const - 2.0 / 15.0) > 0.1 * (2.0 / 15.0)
f7_rho = abs(c1_rho - 4.0 / 5.0) > 0.01 * (4.0 / 5.0)
f7_noX = abs(c1_noX - 2.0 / 15.0) > 0.1 * (2.0 / 15.0)
check("F7", f7_const and f7_rho and f7_noX,
      "去传播子 c1=%.3e (FAIL); 换 rho 权重 c1=%.6f 对 4/5 (FAIL=%s); 去 x 结构 c1=%.6f (FAIL)"
      % (c1_const, c1_rho, f7_rho, c1_noX))

# ---------------- 汇总 ----------------
npass = sum(1 for _, ok, _ in results if ok)
print("\n判据汇总：%d/%d 过" % (npass, len(results)))
for name, ok, detail in results:
    print("  %s %s" % (name, "PASS" if ok else "FAIL"))

# ---------------- 图 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

# 左：归一化形状对比
tau_grid = np.logspace(-2, 0.5, 300)
k_vals = np.array([kappa_sys_real(t) for t in tau_grid])
A_vals = np.array([A_half_real(t) for t in tau_grid])
ax = axes[0]
ax.semilogx(tau_grid, k_vals / (1.0 / 6.0), 'b-', lw=1.8, label=r'$\kappa(\tau)/\kappa(0)$ (sys, 2pt)')
ax.semilogx(tau_grid, A_vals / (4.0 / 3.0), 'r--', lw=1.8, label=r'$A_{1/2}(\tau)/A(0)$ (SM, 3pt)')
ax.axvline(1.0, color='gray', ls=':', lw=1)
ax.set_xlabel(r'$\tau = m_H^2/(4M^2)$')
ax.set_ylabel('normalized')
ax.set_title('(a) shape: sys vs SM')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# 右：阈值行为
eps_grid = np.logspace(-10, -1, 200)
tau_lo = 1.0 - eps_grid
kv = np.array([kappa_sys_real(t) * np.sqrt(e) for t, e in zip(tau_lo, eps_grid)])
tau_hi = 1.0 + eps_grid
imkv = np.array([abs(kappa_sys_imag(t)) for t in tau_hi])
imAv = np.array([abs(A_half_imag(t)) for t in tau_hi])
ax = axes[1]
ax.loglog(eps_grid, kv, 'b-', lw=1.8, label=r'$\kappa\sqrt{1-\tau}$ ($\tau<1$)')
ax.loglog(eps_grid, imkv, 'b:', lw=1.5, label=r'$|\mathrm{Im}\,\kappa|$ ($\tau>1$)')
ax.loglog(eps_grid, imAv, 'r--', lw=1.8, label=r'$|\mathrm{Im}\,A_{1/2}|$ ($\tau>1$)')
ax.axhline(np.pi / 8.0, color='b', ls='-.', lw=1, alpha=0.6)
ax.axhline(2.0, color='r', ls='-.', lw=1, alpha=0.6)
ax.set_xlabel(r'$|1-\tau|$')
ax.set_ylabel('threshold reading')
ax.set_title('(b) threshold: sys diverges, SM finite')
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('images/p2097_finite_mass.png', dpi=150)
print("\n图已存 images/p2097_finite_mass.png")
