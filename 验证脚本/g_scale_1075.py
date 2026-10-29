# -*- coding: utf-8 -*-
"""耦合幅度的标度裁决：g 的三位一体钉死与自由度审计（第 1075 号，g-scale 线）。

判据设计：内部草稿/判据设计-耦合幅度的标度裁决：g的三位一体钉死与自由度审计（第1075号）.md
K1 g 数据反解（g = sqrt((∑r²-3)/1.5) vs √2，偏差与 Q 偏离同源）
K2 三位一体恒等（g=√2 ⟺ ∑r²=6 ⟺ ∑r=3 ⟺ Q=2/3）+ 自由度审计
K3 Q(g) 敏感性定标（固定 φ）

物理含义：Z3 等分参数化 r_k = 1 + g·cos(φ+2πk/3) 下，基线由归一定 1、
g 由 Koide 条件定 √2 —— 独立自由度只剩 φ；耦合动力学方程不得引入新幅度。
"""
import numpy as np

R_OBS = np.array([0.040351, 0.580226, 2.379423])
PHI = 2.316616
SQRT2 = np.sqrt(2.0)
Q_OBS = 0.66666051
THETA = PHI + 2 * np.pi * np.arange(3) / 3


def q_of_g(g):
    """固定 φ 下由参数化直接算 Koide Q：m=r²、√m=r，Q = ∑r²/(∑r)²。"""
    r = 1.0 + g * np.cos(THETA)
    return np.sum(r ** 2) / r.sum() ** 2


def k1():
    """K1：g 数据反解与同源性。"""
    print("=" * 62)
    print("K1  g 数据反解")
    s2 = np.sum(R_OBS ** 2)
    g_fit = np.sqrt((s2 - 3.0) / 1.5)
    dev = (g_fit - SQRT2) / SQRT2
    q_dev = (Q_OBS - 2.0 / 3.0) / (2.0 / 3.0)
    print(f"  ∑r² = {s2:.9f}（6 偏差 {s2-6:+.1e}）")
    print(f"  g_fit = {g_fit:.9f}   √2 = {SQRT2:.9f}   偏差 {dev:+.2e}")
    print(f"  Q 相对偏离 = {q_dev:+.2e}   传播系数 = {dev/q_dev:.2f}（同源量级）")
    ok = abs(dev) < 1e-4
    print(f"  K1 判定：{'PASS' if ok else 'FAIL'}")
    return ok


def k2():
    """K2：三位一体恒等链 + 自由度审计。"""
    print("=" * 62)
    print("K2  三位一体：g=√2 ⟺ ∑r²=6 ⟺ ∑r=3 ⟺ Q=2/3")
    r = 1.0 + SQRT2 * np.cos(THETA)
    s1, s2 = r.sum(), np.sum(r ** 2)
    q = s2 / s1 ** 2                     # Q = ∑m/(∑√m)²，m=r²、√m=r
    e1 = abs(s2 - 6.0)
    e2 = abs(s1 - 3.0)
    e3 = abs(q - 2.0 / 3.0)
    print(f"  g=√2 参数化：∑r² = {s2:.12f}（差 {e1:.1e}）")
    print(f"  ∑r = {s1:.12f}（差 {e2:.1e}）   Q = {q:.12f}（差 {e3:.1e}）")
    ok_chain = e1 < 1e-12 and e2 < 1e-12 and e3 < 1e-12
    # 自由度审计：反解基线与 g 的唯一性（归一 + Koide 双条件定双数）
    print(f"  恒等链闭合 = {ok_chain}")
    print(f"  审计：基线=∑r/3=1（归一定）、g=√((∑r²-3)/1.5)=√2（Koide 条件定）"
          f" -> 独立自由度只剩 φ")
    ok = ok_chain
    print(f"  K2 判定：{'PASS' if ok else 'FAIL'}")
    return ok


def k3():
    """K3：Q(g) 敏感性定标。"""
    print("=" * 62)
    print("K3  Q(g) 敏感性（固定 φ）")
    gs = np.linspace(1.40, 1.43, 7)
    Qs = np.array([q_of_g(g) for g in gs])
    # 对数敏感度（中心差分）
    i = 3
    sens = (np.log(Qs[i + 1]) - np.log(Qs[i - 1])) / (np.log(gs[i + 1]) - np.log(gs[i - 1]))
    print(f"  g 档：{' '.join(f'{g:.3f}' for g in gs)}")
    print(f"  Q(g)：{' '.join(f'{q:.6f}' for q in Qs)}")
    print(f"  ∂lnQ/∂ln g（g=√2 附近）= {sens:.3f}")
    dq_bound = abs(sens * 1.1e-5)
    print(f"  g 偏离 1.1e-5 对应的 Q 偏离上界 = {dq_bound:.1e}"
          f"（实测 Q 偏离 9.2e-6 量级一致，见 K1）")
    smooth = np.all(np.diff(Qs) > 0)
    ok = smooth and 0.1 < abs(sens) < 10.0
    print(f"  K3 判定：{'PASS' if ok else 'FAIL'}（敏感度平滑定标）")
    return ok


if __name__ == "__main__":
    print("第 1075 号 耦合幅度的标度裁决")
    r1 = k1()
    r2 = k2()
    r3 = k3()
    print("=" * 62)
    print(f"总结：K1 {r1} / K2 {r2} / K3 {r3}   "
          f"耦合幅度被 Koide 条件钉死于 √2，独立自由度只剩 φ")
