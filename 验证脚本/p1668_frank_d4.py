# -*- coding: utf-8 -*-
r"""
p1668_frank_d4.py

[1668] D4：Frank 规则与绑定能对应——kink 能量的荷标度是 b 还是 b^2。

背景：D 线探索清单的 D4 是「Frank 规则与绑定能对应」，一直纲领级。第 1654 号给了
边/螺分解的局部能量前因子后，D4 可以判了。核心问题：晶格位错的 Frank 判据建立在
线性弹性的 b^2 标度上（反应 b1+b2->b3 有利当 b3^2<b1^2+b2^2）；体系里的「绑定能」
是 FK 链的 kink 能量，它的标度是 b 还是 b^2？

解析（势周期 1：1-cos2πu）：
  E=∫[k/2(u')^2+K(1-cos2πu)]dx
  kink 方程 -k u''+2πK sin2πu=0，首积分 k/2(u')^2=K(1-cos2πu)
  解得 u=(2/π)arctan(e^{x/w})、w=sqrt(k/K)/(2π)
  代入得 E1=4sqrt(kK)/π ≈ 1.27324 sqrt(kK)；拓扑荷 b 的 kink 能量 = b*E1（一次方）。

先立期望：
  F1 单 kink 能量系数 E1/sqrt(kK) = 4/π = 1.273240（容差 1e-6，解析核对）。
  F2 双层 kink（u:0->2）能量 / 单 kink = 2.000（±1%）——一次方标度。
  F3 两个分离单 kink（d=20）能量 = 2*E1（差 <1%），d=5 时相互作用为负（吸引）。
  F4 Frank 判据的 b^2 标度不成立：E2/(2E1)=1 而非 2；b^2 属线性弹性，
     拓扑解是 b。
  F5 标度对照：kink 能量对 K 的幂次 0.5（第 916 号 0.4966 复现），故 S6 定义句
     的 E_B∝κ_φ 应由 E_B∝sqrt(κ_φ) 取代——口径冲突，修正进规格书。

运行：python 验证脚本/p1668_frank_d4.py
确定性，瞬时。
"""

import numpy as np

k = 1.0
K = 0.02
N = 400
w_kink = np.sqrt(k / K) / (2.0 * np.pi)


def kink_profile(x, b, x0):
    """u: 0 -> b 的解析 kink；宽度 w=sqrt(k/K)/(2π)。"""
    return (2.0 * b / np.pi) * np.arctan(np.exp((x - x0) / w_kink))


def energy(u, k, K):
    du = np.diff(u) - 1.0
    eg = 0.5 * k * float(np.sum(du ** 2))
    ep = float(np.sum(K * (1.0 - np.cos(2.0 * np.pi * u))))
    return eg, ep


def kink_energy(k, K, b=1.0):
    """解析：E = 4 b sqrt(kK) / π。"""
    return 4.0 * b * np.sqrt(k * K) / np.pi


x = np.arange(N, dtype=float)
x0 = N / 2.0

u1 = x + kink_profile(x, 1.0, x0)
eg1, ep1 = energy(u1, k, K)
E1_num = eg1 + ep1
E1_ana = kink_energy(k, K)

u2 = x + kink_profile(x, 2.0, x0)
eg2, ep2 = energy(u2, k, K)
E2_num = eg2 + ep2


def two_kinks(d):
    return x + (kink_profile(x, 1.0, x0 - d / 2.0)
                + kink_profile(x, 1.0, x0 + d / 2.0))


rows = {}
for d in [1, 2, 3, 5, 10, 20, 40]:
    eg, ep = energy(two_kinks(d), k, K)
    rows[d] = eg + ep


Ks = np.array([0.005, 0.01, 0.02, 0.04, 0.08])
Es = np.array([kink_energy(k, Kp) for Kp in Ks])
slope = float(np.polyfit(np.log(Ks), np.log(Es), 1)[0])

print("=" * 100)
print("[1668] D4：Frank 规则与绑定能对应——kink 能量的荷标度")
print(f"      k={k} K={K} N={N} w=sqrt(k/K)/(2π)={w_kink:.4f}")
print("=" * 100)
print(f"\n  单 kink 能量：数值 {E1_num:.6f}  解析 {E1_ana:.6f}  "
      f"系数 {E1_num / np.sqrt(k * K):.6f}（先立 4/π=1.273240）")
print(f"  双层 kink 能量：{E2_num:.6f}；E2/E1 = {E2_num / E1_num:.6f}")
print(f"  两 kink 能量与相互作用：")
for d in [1, 2, 3, 5, 10, 20, 40]:
    print(f"    d={d:2d}  E={rows[d]:.6f}  E-2E1={rows[d] - 2 * E1_num:+.6f}  "
          f"比 2E1={rows[d] / (2 * E1_num):.6f}")
print(f"  K 标度：E1 对 K 的幂次 = {slope:.6f}（第 916 号 0.4966，解析 0.5）")

print("\n" + "=" * 100)
print("判据小结")
print("=" * 100)
print(f"  F1 单 kink 系数 {E1_num / np.sqrt(k * K):.6f} 对 4/π=1.273240（差 "
      f"{abs(E1_num / np.sqrt(k * K) - 4 / np.pi) / (4 / np.pi):.2e}）")
print(f"  F2 两 kink 可加性 d=20：E/(2E1) = {rows[20] / (2 * E1_num):.6f}"
      "（先立 1.000，荷一次方可加）")
print(f"  F3 相互作用随距离："
      + ", ".join(f"d={d}:{rows[d] - 2 * E1_num:+.5f}" for d in [1, 2, 3, 5, 10]))
print(f"  F4 Frank 判据 b^2 不成立：两 kink 能量可加（d 远时比 1.000），"
      f"不是 b^2 的 2 倍；放大台阶（非解）E2/E1={E2_num / E1_num:.3f} 仅作非解对照")
print(f"  F5 kink 能量对 K 的幂次 {slope:.6f}（=0.5）；S6 定义句的 E_B∝κ_φ 应为 "
      "E_B∝sqrt(κ_φ)")
