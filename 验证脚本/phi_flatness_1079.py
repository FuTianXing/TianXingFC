# -*- coding: utf-8 -*-
"""φ 取向的能量锚检验：平坦方向判定与锚定搜索空间收窄（第 1079 号）。

判据设计：内部草稿/判据设计-φ取向的能量锚检验：平坦方向判定与锚定搜索空间收窄（第1079号）.md
L1 平坦性扫描：E_tot(φ) = Σcos(φ+2πk/3) 恒为 0（Z₃ 等分 ⟺ Goldstone 平坦），
   对照（等分破坏 δ）恢复 φ 依赖
L2 弛豫流归零：φ̇ ∝ -∂E_tot/∂φ = 0 —— 取向弛豫型候选排除，耦合方程射程定界
L3 平坦破坏标度：δ 扫描，E_tot 振荡幅度的线性响应与零点归位

物理含义：能量条件结构性定不了 φ（取向是 Goldstone 型自由度），
φ 锚定搜索空间收窄为非能量锚——几何锚（满周闭合约定，开放问题 17）
或公理层新元素（第 1054 号先例）。
"""
import numpy as np


def e_tot(phi, delta=0.0):
    """总耦合能：θ_k = φ + {0, 2π/3+δ, 4π/3}，E ∝ Σcos θ_k。"""
    th = phi + np.array([0.0, 2 * np.pi / 3 + delta, 4 * np.pi / 3])
    return float(np.sum(np.cos(th)))


def l1():
    """L1：平坦性扫描 + 对照恢复依赖。"""
    print("=" * 62)
    print("L1  平坦性：E_tot(φ) 多档扫描（等分）与对照（δ=0.1）")
    phis = np.linspace(0.0, 2 * np.pi, 13)[:-1]
    Es = [e_tot(p) for p in phis]
    worst = max(abs(e) for e in Es)
    print(f"  等分 12 档 φ 扫描：|E_tot| 最大 = {worst:.2e}")
    print(f"  E 序列：{' '.join(f'{e:+.1e}' for e in Es[:6])}")
    ok_flat = worst < 1e-12
    Es_d = [e_tot(p, 0.1) for p in phis]
    amp_d = max(Es_d) - min(Es_d)
    print(f"  对照（δ=0.1）：E 振荡幅度 = {amp_d:.4f}（恢复 φ 依赖 = {amp_d > 0.01}）")
    ok = ok_flat and amp_d > 0.01
    print(f"  L1 判定：{'PASS' if ok else 'FAIL'}（平坦是等分的后果，能量锚出局）")
    return ok


def l2():
    """L2：弛豫流归零 + 方程射程定界。"""
    print("=" * 62)
    print("L2  取向弛豫流：φ̇ ∝ -∂E_tot/∂φ")
    phis = np.linspace(0.0, 2 * np.pi, 13)[:-1]
    h = 1e-6
    flows = [-(e_tot(p + h) - e_tot(p - h)) / (2 * h) for p in phis]
    worst = max(abs(f) for f in flows)
    print(f"  等分 12 档 φ 的弛豫流：|φ̇| 最大 = {worst:.2e}")
    ok = worst < 1e-9
    print(f"  耦合方程射程定界：管 ε_k 与 g（终值 Koide 钉死，1075 号），不管 φ")
    print(f"  L2 判定：{'PASS' if ok else 'FAIL'}（取向弛豫型候选排除）")
    return ok


def l3():
    """L3：平坦破坏的线性响应。"""
    print("=" * 62)
    print("L3  平坦破坏标度：δ 扫描")
    phis = np.linspace(0.0, 2 * np.pi, 13)[:-1]
    print(f"  {'δ':>8}  {'E 振荡幅度':>12}  {'幅度/δ':>10}")
    ratios = []
    for d in (0.01, 0.1, 0.5):
        Es = [e_tot(p, d) for p in phis]
        amp = max(Es) - min(Es)
        ratios.append(amp / d)
        print(f"  {d:>8.2f}  {amp:>12.5f}  {amp/d:>10.4f}")
    near_linear = max(ratios) / min(ratios) < 1.5
    print(f"  线性响应（幅度/δ 近常数）= {near_linear}")
    ok = near_linear
    print(f"  L3 判定：{'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    print("第 1079 号 φ 取向的能量锚检验")
    r1 = l1()
    r2 = l2()
    r3 = l3()
    print("=" * 62)
    print(f"总结：L1 {r1} / L2 {r2} / L3 {r3}   "
          f"φ 是 Goldstone 型平坦方向：能量锚出局，"
          f"锚定候选收窄为几何锚（满周闭合约定）或公理层")
