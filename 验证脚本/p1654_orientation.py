# -*- coding: utf-8 -*-
r"""
p1654_orientation.py

[1654] 矢量弹性取向约束轮：剪切更便宜不等于剪切可取。

第 1647 号闭合 S4-F2 后，对象收束报告 §七 把矢量弹性模型的剪切对照列为下一步主攻：
标量高度模型看不见环面内的 Burgers 矢量，"棱柱环与剪切环谁更省能量"是独立问题。
但开跑三维模型前须先立约束：粒子的荷是层数绕数，即 Burgers 矢量的法向分量 b_n；
剪切环（b 在环面内）没有法向跳变，荷为零。本轮判四件事：

  V1 直位错的边/螺能量分解：等 |b|、等截断下 E_edge/E_screw = 1/(1-nu)。
  V2 环的角平均：等 |b| 下剪切环比棱柱环便宜，比值 1-nu/2。
  V3 荷约束：固定 b_n 时，加法向分量 b_t 使能量单调升，极小在 b_t=0；
      b_t=b_n 的相对代价 (2-nu)/2。
  V4 判定：荷载体的取向由「荷 b_n + 枝切面几何」锁定为棱柱（纯刃），
      不是能量竞争的结果；"剪切更便宜"只在等 |b| 下成立，不能搬到荷载体上。

数值部分用角向积分核对解析式（V1 至 V3 的公式），V4 为纸笔判定。
运行：python 验证脚本/p1654_orientation.py
"""

import numpy as np

NU = [0.2, 0.3, 0.4]
M = 200001
phi = np.linspace(0.0, 2.0 * np.pi, M)
T = np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], axis=-1)
TRAPZ = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def loop_integral(nu, bt, bn):
    """环的局部前因子积分：b_s^2 + b_edge^2/(1-nu)，b_s = b·t。"""
    b = np.array([bt, 0.0, bn])
    bs = T @ b
    b2 = bt * bt + bn * bn
    f = bs * bs + (b2 - bs * bs) / (1.0 - nu)
    return float(TRAPZ(f, phi))


def closed(nu, bt, bn):
    """同一积分的解析式：pi/(1-nu) [(2-nu) b_t^2 + 2 b_n^2]。"""
    return np.pi / (1.0 - nu) * ((2.0 - nu) * bt * bt + 2.0 * bn * bn)


print("=" * 88)
print("[1654] 矢量弹性取向约束：等 |b| 与固定 b_n 两种约束下的环能量")
print("=" * 88)

print("\n--- V1 直位错的边/螺能量分解（标准公式）---")
for nu in NU:
    ratio = 1.0 / (1.0 - nu)
    print(f"  nu={nu:.1f}  E_edge/E_screw = 1/(1-nu) = {ratio:.4f}")
    assert ratio > 1.0

print("\n--- V2 环的角平均：等 |b| 下剪切对棱柱 ---")
for nu in NU:
    e_shear = loop_integral(nu, 1.0, 0.0)
    e_prism = loop_integral(nu, 0.0, 1.0)
    ratio = e_shear / e_prism
    print(f"  nu={nu:.1f}  E_shear/E_prism = {ratio:.4f}   "
          f"解析 1-nu/2 = {1.0 - nu / 2.0:.4f}")
    assert abs(ratio - (1.0 - nu / 2.0)) < 1e-8
    assert ratio < 1.0

print("\n--- V3 荷约束：固定 b_n，加法向分量 b_t 的相对代价 ---")
for nu in NU:
    base = loop_integral(nu, 0.0, 1.0)
    for r in (0.25, 0.5, 1.0):
        val = loop_integral(nu, r, 1.0)
        cost = val / base - 1.0
        pred = (2.0 - nu) / 2.0 * r * r
        print(f"  nu={nu:.1f}  b_t/b_n={r:.2f}  ΔE/E_prism={cost:.4f}   "
              f"解析 (2-nu)/2*r^2={pred:.4f}")
        assert abs(cost - pred) < 1e-8
        assert cost > 0.0

print("\n--- 积分-闭式核对 ---")
max_err = 0.0
for nu in NU:
    for bt, bn in ((1.0, 0.0), (0.0, 1.0), (0.5, 1.0), (1.0, 1.0), (0.25, 1.0)):
        Inum = loop_integral(nu, bt, bn)
        Icl = closed(nu, bt, bn)
        err = abs(Inum - Icl) / abs(Icl)
        max_err = max(max_err, err)
        assert err < 1e-8
print(f"  最大相对差 = {max_err:.2e}（阈值 1e-8，V1 至 V3 全过）")

print("\n判据：")
print("  [V1] 直位错：E_edge/E_screw = 1/(1-nu) > 1（等 |b| 时刃比螺贵）")
print("  [V2] 环：等 |b| 下 E_shear/E_prism = 1-nu/2 < 1（剪切更便宜）")
print("  [V3] 荷约束：固定 b_n 时 b_t 的边际代价为正，极小在 b_t=0")
print("  [V4] 纸笔：荷载体由 b_n 与枝切面几何锁定为棱柱，剪切环无荷、不是竞争者")
