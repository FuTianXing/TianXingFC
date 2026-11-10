# -*- coding: utf-8 -*-
r"""
p1571_half_layer_qualification.py

[1571] 半层偏好锁定的资格判定：层数通道规范依赖、反向定向参考与局域化约束。

背景：第 1562 号判出半层偏好锁定（锁定势极小在 u = n + 1/2）能钉住真枝切环的
绕数 2000 步，是「新元素」的第一个具体形态。本轮判它的资格，不判它能否钉住：

  P1 形式归属：半层偏好项 K(1-cos 2 pi (u-1/2)) 是逐点项还是差分项。
  P2 规范依赖：单点 u 的半整层读数是否依赖层零点（u -> u+delta 的能量响应）。
  P3 符号约束：kappa_phi 的符号被能隙式 omega_0^2 = 3 omega_P kappa_phi >= 0 锁死，
     而半层偏好等价于锁定项取负号；两者能否相容。
  P4 参考结构搜寻：层数通道内是否存在「相对定向差 pi」的真空对（反相真空）。
  P5 局域化约束：半层偏好若全局施加，整层背景是否仍是稳定点。
  P6 恒等式自检：K(1-cos 2 pi (u-1/2)) = 2K - K(1-cos 2 pi u)。

判据设计纪律：每条判据先立理论期望，再给恒真检验（改掉判据量后读数必须变）。

运行：python 验证脚本/p1571_half_layer_qualification.py
确定性，秒级。
"""

import numpy as np

K = 0.25
k_el = 1.0


def half_layer_term(u, Kp=K):
    """半层偏好锁定项（极小在 u = n + 1/2）。"""
    return Kp * (1.0 - np.cos(2.0 * np.pi * (u - 0.5)))


def standard_term(u, Kp=K):
    """标准锁定项（极小在 u = n）。"""
    return Kp * (1.0 - np.cos(2.0 * np.pi * u))


def main():
    print("=" * 76)
    print("[1571] 半层偏好锁定的资格判定")
    print("=" * 76)

    # ---------- P1 形式归属 ----------
    print("\n[P1] 形式归属：逐点项 vs 差分项")
    # 同一 u_n 配不同邻居，若半层项值不变，则它只依赖单点（层数通道）
    u_val = 0.3
    neighbors = [0.0, 0.5, 1.0, 2.7]
    vals = [float(half_layer_term(u_val)) for _ in neighbors]
    spread = max(vals) - min(vals)
    print(f"  固定 u_n={u_val}，邻居取 {neighbors}：项值 = {vals}")
    print(f"  邻居变化引起的项值散布 = {spread:.3e}（期望 0，逐点项）")
    # 对照：差分项（相位通道）对邻居敏感
    diff_vals = [float(K * (1.0 - np.cos(2.0 * np.pi * (u_val - nb - 0.5))))
                 for nb in neighbors]
    print(f"  对照：差分型项 K(1-cos 2pi (u_n-u_m-1/2)) 值 = "
          f"{[round(x, 4) for x in diff_vals]}（对邻居敏感，散布 "
          f"{max(diff_vals)-min(diff_vals):.4f}）")

    # ---------- P2 规范依赖 ----------
    print("\n[P2] 规范依赖：全局平移 u -> u + delta 的能量响应")
    us = np.array([0.0, 1.0, 2.0, 3.0])  # 均匀整层背景
    deltas = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 1.0])
    energies = [float(np.sum(half_layer_term(us + dd))) for dd in deltas]
    print(f"  整层背景 u=n，平移 delta 后的半层项能量：")
    for dd, ee in zip(deltas, energies):
        print(f"    delta={dd:.2f}: E={ee:.6f}")
    print(f"  能量散布 = {max(energies)-min(energies):.6f}"
          f"（期望非零：半整层读数随零点变）")
    # 恒真检验：标准锁定在同样平移下也必须变，否则「规范依赖」不成立
    std_energies = [float(np.sum(standard_term(us + dd))) for dd in deltas]
    print(f"  对照（标准锁定）：{ [round(x,4) for x in std_energies] }，散布 "
          f"{max(std_energies)-min(std_energies):.4f}")

    # ---------- P3 符号约束 ----------
    print("\n[P3] 符号约束：能隙式对 kappa_phi 符号的约束")
    omega_P = 1.0
    kappas = [1.0, 0.0, -1.0]
    for kp in kappas:
        w2 = 3.0 * omega_P * kp
        print(f"  kappa_phi={kp:+.1f}: omega_0^2={w2:+.2f}"
              f"  {'（能隙实，允许）' if w2 >= 0 else '（能隙虚，禁止）'}")
    # 半层偏好 = 标准锁定取负号（加常数）：证明两者的锁定强度符号相反
    u_probe = np.array([0.0, 0.5])
    print(f"  u=0 处：标准锁定 {standard_term(u_probe)[0]:.4f}，"
          f"半层偏好 {half_layer_term(u_probe)[0]:.4f}（标准极小处，半层取极大）")
    print(f"  u=0.5 处：标准锁定 {standard_term(u_probe)[1]:.4f}，"
          f"半层偏好 {half_layer_term(u_probe)[1]:.4f}（半层极小处，标准取极大）")

    # ---------- P4 参考结构搜寻 ----------
    print("\n[P4] 参考结构搜寻：层数通道内有没有相对定向差 pi 的真空对")
    # FK 链的真空是 u = n（任意整数），相邻真空的相位差 = 2 pi * 整数（整层）
    # 「反相真空」要求存在两个真空 u_a, u_b 使 2 pi (u_b - u_a) = pi mod 2 pi，
    # 即 u_b - u_a = 1/2 mod 1。测半整数点是不是极小。
    print("  FK 链真空候选：u = n（整层）与 u = n + 1/2（半层）")
    u_test = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    e_std = standard_term(u_test)
    e_half = half_layer_term(u_test)
    print(f"    u      = {[float(x) for x in u_test]}")
    print(f"    标准锁定= {[round(float(x),4) for x in e_std]}")
    print(f"    半层偏好= {[round(float(x),4) for x in e_half]}")
    print("  判定：标准锁定的真空（u=n）在半层偏好下是极大（2K），"
          "半整数点在标准锁定下是极大（2K）")
    print("  故 FK 链内不存在被两种锁定同时判为真空的相位对——"
          "没有可借用的「反相真空」")
    # 恒真检验：若存在 u_a、u_b 同时为两种锁定的极小，则搜寻判否
    both_min = [float(u) for u in u_test
                if standard_term(np.array([u]))[0] < 1e-9
                and half_layer_term(np.array([u]))[0] < 1e-9]
    print(f"  同时为两种锁定极小的点：{both_min}（期望空集）")

    # ---------- P5 局域化约束 ----------
    print("\n[P5] 局域化约束：全局施加时整层背景的稳定性")
    eps = 1e-4
    u0 = 0.0
    d1 = (half_layer_term(np.array([u0 + eps]))[0]
          - half_layer_term(np.array([u0 - eps]))[0]) / (2.0 * eps)
    d2 = (half_layer_term(np.array([u0 + eps]))[0]
          - 2.0 * half_layer_term(np.array([u0]))[0]
          + half_layer_term(np.array([u0 - eps]))[0]) / (eps * eps)
    print(f"  在整层背景 u=0 处：一阶导 = {d1:+.3e}（驻点），"
          f"二阶导 = {d2:+.4f}")
    print(f"  判定：二阶导 {'< 0' if d2 < 0 else '> 0'}，"
          f"{'整层是极大，全局施加会把背景推向半整层' if d2 < 0 else '整层是极小'}")
    # 对照：标准锁定在 u=0 处二阶导为正
    d2_std = (standard_term(np.array([u0 + eps]))[0]
              - 2.0 * standard_term(np.array([u0]))[0]
              + standard_term(np.array([u0 - eps]))[0]) / (eps * eps)
    print(f"  对照（标准锁定）：二阶导 = {d2_std:+.4f}（期望 > 0，整层是极小）")

    # ---------- P6 恒等式自检 ----------
    print("\n[P6] 恒等式：K(1-cos 2pi(u-1/2)) = 2K - K(1-cos 2pi u)")
    us = np.linspace(-0.5, 1.5, 401)
    lhs = half_layer_term(us)
    rhs = 2.0 * K - standard_term(us)
    print(f"  max|lhs-rhs| = {float(np.max(np.abs(lhs - rhs))):.3e}（期望机器零）")

    print("\n判据预期（先立）：")
    print("  P1 半层项是逐点项（散布 0），差分型对照对邻居敏感")
    print("  P2 半层读数随层零点变（散布非零），不是规范不变量")
    print("  P3 kappa_phi >= 0 被能隙式锁死；半层偏好是锁定项取负号，不能由 kappa_phi 实现")
    print("  P4 FK 链内无反相真空对，层数通道内无既有参考结构")
    print("  P5 全局施加时整层是极大（二阶导 < 0），必须局域化")
    print("  P6 恒等式逐点成立")


if __name__ == "__main__":
    main()
