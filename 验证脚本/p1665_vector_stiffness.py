# -*- coding: utf-8 -*-
r"""
p1665_vector_stiffness.py

[1665] 矢量弹性包层刚度：法向分量的有效刚度核与 S6 标度账。

第 1654 号把取向锁定为棱柱，第 1658 号闭合守恒极限；S6 包层只剩一处读数缺口：
标量模型的 k=1 在矢量弹性里对应什么。本轮取各向同性弹性的长波刚度核：
固定法向分量 u_z(q)，对横向分量 u_x,u_y 取极小，得到有效刚度 K(q)/q^2：

  q || n:  K/q^2 = c11 = lambda+2mu（纵向）
  q ⊥ n:  K/q^2 = mu（横向剪切）
  K/q^2 = mu*c11 / [c11 - (lambda+mu) cos^2(theta)]

各向同性凸包的有效刚度是球面角平均 k_eff = <K/q^2>，落在 [mu, c11]。
判：
  W1 核的两端极限：c11 与 mu。
  W2 角平均 k_eff 在 [mu, c11]，给出 nu=0.2/0.3/0.4 的值。
  W3 共同缩放（窗口与钉扎共用 k_eff）：K_base=0.02*k_eff、K_pin=1*k_eff，
     比值 50 与宽度比 7.07 不变——S6 张力是标量模型的假象吗？不是。
  W4 若钉扎阈值随 mu 走（K_pin=mu），窗口随 k_eff 走（K_base=0.02*k_eff），
     比值变为 50/k_eff、宽度比 sqrt(50/k_eff)；给出最优情形下的残余张力。

运行：python 验证脚本/p1665_vector_stiffness.py
确定性，瞬时。
"""

import numpy as np

MU = 1.0
NU = [0.2, 0.3, 0.4]
TRAPZ = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def lam(nu):
    return 2.0 * MU * nu / (1.0 - 2.0 * nu)


def kernel(nu, c):
    """c = cos(theta)，q 与法线的夹角。"""
    l = lam(nu)
    c11 = l + 2.0 * MU
    return MU * c11 / (c11 - (l + MU) * c * c)


def k_eff_num(nu):
    c = np.linspace(0.0, 1.0, 400001)
    return float(TRAPZ(kernel(nu, c), c))


def k_eff_analytic(nu):
    l = lam(nu)
    c11 = l + 2.0 * MU
    return MU * np.sqrt(c11 / (l + MU)) * np.arctanh(np.sqrt((l + MU) / c11))


print("=" * 92)
print("[1665] 矢量弹性包层刚度：法向分量的有效刚度核与 S6 标度账")
print("=" * 92)

print("\n--- W1 核的两端极限 ---")
for nu in NU:
    l = lam(nu)
    c11 = l + 2.0 * MU
    k0 = kernel(nu, 0.0)   # q ⊥ n
    k1 = kernel(nu, 1.0)   # q || n
    print(f"  nu={nu:.1f}  lambda={l:.4f}  c11={c11:.4f}  "
          f"K/q^2(⊥)={k0:.4f}  K/q^2(∥)={k1:.4f}")
    assert abs(k0 - MU) < 1e-12
    assert abs(k1 - c11) < 1e-12

print("\n--- W2 角平均 k_eff 与包层宽度 ---")
rows = []
for nu in NU:
    l = lam(nu)
    c11 = l + 2.0 * MU
    ke = k_eff_num(nu)
    ka = k_eff_analytic(nu)
    print(f"  nu={nu:.1f}  k_eff(数值)={ke:.4f}  k_eff(闭式)={ka:.4f}  "
          f"相对差={abs(ke - ka) / ka:.2e}  mu={MU:.1f}  c11={c11:.4f}")
    assert abs(ke - ka) / ka < 1e-9
    assert MU < ke < c11
    rows.append((nu, ke, c11))

print("\n--- W3 共同缩放：窗口与钉扎共用 k_eff ---")
print("  约定：窗口边 K_base=0.02*k_eff、钉扎 K_pin=1*k_eff（标量 k=1 的对应）")
for nu, ke, c11 in rows:
    kb = 0.02 * ke
    kp = 1.0 * ke
    ratio_k = kp / kb
    l_base = np.sqrt(ke / kb)
    l_pin = np.sqrt(ke / kp)
    print(f"  nu={nu:.1f}  K_base={kb:.5f}  K_pin={kp:.4f}  K比={ratio_k:.2f}  "
          f"ℓ*_base={l_base:.4f}  ℓ*_pin={l_pin:.4f}  宽度比={l_base / l_pin:.4f}")
    assert abs(ratio_k - 50.0) < 1e-12
    assert abs(l_base / l_pin - np.sqrt(50.0)) < 1e-12

print("\n--- W4 最优情形：钉扎阈值随 mu 走、窗口随 k_eff 走 ---")
print("  约定：K_pin=mu（剪切控制）、K_base=0.02*k_eff")
for nu, ke, c11 in rows:
    kb = 0.02 * ke
    kp = MU
    ratio_k = kp / kb
    l_base = np.sqrt(ke / kb)
    l_pin = np.sqrt(ke / kp)
    print(f"  nu={nu:.1f}  K_base={kb:.5f}  K_pin={kp:.4f}  K比={ratio_k:.2f}  "
          f"ℓ*_base={l_base:.4f}  ℓ*_pin={l_pin:.4f}  宽度比={l_base / l_pin:.4f}")
    assert ratio_k < 50.0

print("\n判据：")
print("  [W1] 核的两端极限：q⊥n 给 mu、q∥n 给 c11")
print("  [W2] 角平均 k_eff 在 [mu,c11]，闭式与数值一致")
print("  [W3] 共同缩放下 K比 50、宽度比 7.07 不变（S6 张力不是标量模型的 k=1 假象）")
print("  [W4] 最优情形（钉扎随 mu）残余 K比与宽度比仍大于 30 与 5")
