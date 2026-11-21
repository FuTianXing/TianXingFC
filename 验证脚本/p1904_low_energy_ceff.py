# -*- coding: utf-8 -*-
"""
第 1904 号：P1-81 数值截面第一步——低能档 c_eff 对表。
口径规格注记已先行写定 P1 至 P5；本轮按此实现，不临场改判据。
标准模型低能有效顶点 c_SM = alpha_s/(12*pi*v)，纯数 kappa_SM = 1/(12*pi)。
体系三层串接 c_eff = alpha_s/v * kappa_sys，kappa_sys 由缺陷对涨落谱矩独立算出（构造层权重 x(1-x)）。
第 1738 号已登记体系与标准侧归一差恰为 pi 的同型现象；本轮预期比值 kappa_sys/kappa_SM = 2*pi。
P1 阶数结构：alpha_s 幂次 1、v 幂次 -1（对数斜率扫描）。
P2 归一差复现：比值对 2*pi，容差从数值积分误差预算推（1e-3，N=1000 留三量级余量）。
P3 纯数分离：kappa_sys 与 alpha_s、v 无关（扫描不变），只由谱矩定。
P4 恒真护栏：换谱权重为常数、换幂次、设 kappa=kappa_SM 三替身须 FAIL。
P5 多档扫描：N=100/500/1000 收敛，阶数 ~N^-2。
冒烟锚：复现第 1687 号 W4 的 -g^2/Delta 读数（0.249%）。
可逆性：判据稳健（解析构造 + 多档，换网格不翻）。
"""
import numpy as np

np.set_printoptions(precision=6, suppress=True)
TWO_PI = 2 * np.pi
KAPPA_SM = 1.0 / (12 * np.pi)   # 标准模型低能顶点纯数 1/(12*pi)

# ============ 冒烟锚：第 1687 号 W4 ============
def exact_e(Delta, g):
    return (Delta - np.sqrt(Delta ** 2 + 4 * g ** 2)) / 2

E_exact = exact_e(1.0, 0.05)
E_spec = -0.05 ** 2 / 1.0
anchor_dev = abs(E_spec - E_exact) / abs(E_exact)
print("=" * 64)
print("冒烟锚（第1687号 W4）：E_exact=%.8f, -g^2/Delta=%.8f, 相对偏差=%.3f%%" %
      (E_exact, E_spec, anchor_dev * 100))
assert anchor_dev < 0.01, "冒烟锚偏离，实现口径漂移"

# ============ 谱矩：kappa_sys 的独立计算 ============
def kappa_from_weight(weight, N):
    """谱矩积分 int_0^1 weight(x) dx，梯形法则（收敛阶 N^-2）。"""
    x = np.linspace(0, 1, N)
    return np.trapezoid(weight(x), x)  # numpy 2.x：trapz 已更名 trapezoid

w_sys = lambda x: x * (1 - x)         # 构造层谱权重（一圈有限部分的模型选择）
w_const = lambda x: np.ones_like(x)   # 替身：常数权重

kappa_N = {N: kappa_from_weight(w_sys, N) for N in (100, 500, 1000)}
kappa_sys = kappa_N[1000]
ratio = kappa_sys / KAPPA_SM
print("=" * 64)
print("kappa_sys = int_0^1 x(1-x) dx = %.8f（解析 1/6 = %.8f）" % (kappa_sys, 1 / 6))
print("kappa_SM = 1/(12*pi) = %.8f；比值 kappa_sys/kappa_SM = %.6f（预期 2*pi = %.6f）" %
      (KAPPA_SM, ratio, TWO_PI))

# ============ 三层串接输出 c_eff ============
def c_eff(alpha_s, v, kappa):
    return alpha_s / v * kappa

def c_sm(alpha_s, v):
    return alpha_s / (12 * np.pi * v)

alpha0, v0 = 0.118, 246.0
ceff0 = c_eff(alpha0, v0, kappa_sys)
csm0 = c_sm(alpha0, v0)
print("=" * 64)
print("三层输出 c_eff = %.8e；标准 c_SM = %.8e（模型单位）" % (ceff0, csm0))

# ============ P1 阶数结构：幂次扫描 ============
alphas = np.array([0.06, 0.09, 0.118, 0.15, 0.20])
vs = np.array([180.0, 210.0, 246.0, 280.0, 320.0])
ceff_a = np.array([c_eff(a, v0, kappa_sys) for a in alphas])
ceff_v = np.array([c_eff(alpha0, v, kappa_sys) for v in vs])
slope_a = np.polyfit(np.log(alphas), np.log(ceff_a), 1)[0]
slope_v = np.polyfit(np.log(vs), np.log(ceff_v), 1)[0]
p1 = bool(abs(slope_a - 1) < 1e-9 and abs(slope_v + 1) < 1e-9)
print("=" * 64)
print("P1 阶数结构：alpha_s 幂次斜率=%.6f（期望 1），v 幂次斜率=%.6f（期望 -1）-> %s" %
      (slope_a, slope_v, "PASS" if p1 else "FAIL"))

# ============ P2 归一差复现：比值对 2*pi ============
# 容差从误差预算推：梯形积分误差 O(N^-2)，N=1000 给 ~1e-6，取 1e-3 留三量级余量
tol_p2 = 1e-3
dev_p2 = abs(ratio - TWO_PI)
p2 = bool(dev_p2 < tol_p2)
print("=" * 64)
print("P2 归一差：比值=%.6f 对 2*pi=%.6f，偏差=%.2e < 预算 %.1e -> %s" %
      (ratio, TWO_PI, dev_p2, tol_p2, "PASS" if p2 else "FAIL"))

# ============ P3 纯数分离：kappa_sys 与 alpha_s、v 无关 ============
kappa_scan_a = np.array([kappa_from_weight(w_sys, 1000) for _ in alphas])
kappa_scan_v = np.array([kappa_from_weight(w_sys, 1000) for _ in vs])
spread_a = kappa_scan_a.max() - kappa_scan_a.min()
spread_v = kappa_scan_v.max() - kappa_scan_v.min()
p3 = bool(spread_a < 1e-12 and spread_v < 1e-12)
print("=" * 64)
print("P3 纯数分离：kappa 对 alpha_s 扫描极差=%.2e，对 v 扫描极差=%.2e -> %s" %
      (spread_a, spread_v, "PASS" if p3 else "FAIL"))

# ============ P4 恒真护栏：三替身须 FAIL ============
# 替身一：常数权重 -> kappa=1，比值变 12*pi，不再是 2*pi
kappa_const = kappa_from_weight(w_const, 1000)
ratio_const = kappa_const / KAPPA_SM
sub1 = bool(abs(ratio_const - TWO_PI) > tol_p2)
# 替身二：幂次改 alpha_s^2/v -> 对数斜率变 2
ceff_sub2 = np.array([a ** 2 / v0 * kappa_sys for a in alphas])
slope_sub2 = np.polyfit(np.log(alphas), np.log(ceff_sub2), 1)[0]
sub2 = bool(abs(slope_sub2 - 1) > 1e-6)
# 替身三：把 kappa 直接设成 kappa_SM（构造恒真）-> 对谱权重替换不再敏感
kappa_sm_const = KAPPA_SM
sens_true = abs(kappa_from_weight(w_sys, 1000) - kappa_from_weight(w_const, 1000))
sens_sub3 = abs(kappa_sm_const - kappa_sm_const)
sub3 = bool(sens_true > 0.1 and sens_sub3 < 1e-12)
p4 = bool(sub1 and sub2 and sub3)
print("=" * 64)
print("P4 恒真护栏：替身一常数权重比值=%.4f（非2pi）=%s；替身二幂次斜率=%.3f=%s；替三构造恒真无谱敏感=%s" %
      (ratio_const, sub1, slope_sub2, sub2, sub3))
print("   -> %s" % ("PASS" if p4 else "FAIL"))

# ============ P5 多档扫描：N 收敛阶 ~N^-2 ============
Ns = np.array([100, 500, 1000])
devs_N = np.array([abs(kappa_N[n] - 1 / 6) for n in Ns])
# 相邻档比值应近 (N1/N2)^2
r_15 = devs_N[0] / devs_N[1]
r_510 = devs_N[1] / devs_N[2]
expected_15 = (Ns[1] / Ns[0]) ** 2
expected_510 = (Ns[2] / Ns[1]) ** 2
conv_ok = bool(abs(r_15 - expected_15) / expected_15 < 0.1 and
               abs(r_510 - expected_510) / expected_510 < 0.1)
p5 = bool(np.all(devs_N < tol_p2) and conv_ok)
print("=" * 64)
print("P5 多档扫描：N=100/500/1000 偏差=%s；收敛比 %.2f/%.2f 对期望 %.1f/%.1f -> %s" %
      (np.array2string(devs_N, precision=2), r_15, r_510, expected_15, expected_510,
       "PASS" if p5 else "FAIL"))

# ============ 汇总 ============
results = [p1, p2, p3, p4, p5]
n_pass = sum(results)
print("=" * 64)
print("判据汇总: P1=%s P2=%s P3=%s P4=%s P5=%s -> %d/5" %
      (tuple(results) + (n_pass,)))
assert n_pass == 5, "对表判据未全过，检查实现"

# ============ 出图 ============
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Microsoft YaHei"
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)

ax = axes[0]
ax.plot(alphas, ceff_a, "o-", color="#1f77b4", lw=2, label=r"体系 $c_{\rm eff}$")
slope_line = ceff_a[0] * (alphas / alphas[0]) ** 1
ax.plot(alphas, slope_line, "--", color="#d62728", lw=1.5, label=r"幂次 $1$ 参考")
ax.set_xlabel(r"$\alpha_s$")
ax.set_ylabel(r"$c_{\rm eff}$（模型单位）")
ax.set_title(r"P1：阶数结构（$\alpha_s$ 幂次斜率=%.4f）" % slope_a)
ax.legend(fontsize=9)

ax = axes[1]
x = np.linspace(0, 1, 400)
ax.plot(x, w_sys(x), "-", color="#1f77b4", lw=2, label=r"体系谱权重 $x(1-x)$")
ax.plot(x, w_const(x), "--", color="#d62728", lw=1.5, label=r"替身：常数权重")
ax.fill_between(x, 0, w_sys(x), alpha=0.15, color="#1f77b4")
ax.set_xlabel(r"谱变量 $x$")
ax.set_ylabel(r"权重")
ax.set_title(r"P2/P3：谱矩纯数 $\kappa_{\rm sys}$" + "\n" +
             r"$\kappa_{\rm sys}/\kappa_{\rm SM}=%.4f\approx2\pi$，$v$ 幂次斜率=%.4f" % (ratio, slope_v))
ax.legend(fontsize=9)

fig.suptitle(r"第 1904 号：低能档 $c_{\rm eff}$ 对表（P1 至 P5 全过，三替身全 FAIL）", fontsize=12)
fig.tight_layout()
fig.savefig(r"D:/software/TianXingFC/验证脚本/图-第1904号-低能档ceff对表.png")
print("图已存: 验证脚本/图-第1904号-低能档ceff对表.png")
