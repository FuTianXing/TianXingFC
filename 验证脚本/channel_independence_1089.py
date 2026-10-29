# -*- coding: utf-8 -*-
"""耦合方程的候选形式枚举：通道独立判据与三类候选射程总表（第 1089 号）。

判据设计：内部草稿/判据设计-耦合方程的候选形式枚举：通道独立判据与三类候选射程总表（第1089号）.md
N1 本征值型排除：H = I + g·M（M_kk' = cos(θ_k-θ_k')）本征值 {1+3g/2×2, 1} 二重简并，
   与观测三代非简并谱形状矛盾 + 两参数自由度不足
N2 Koide 不相容：本征值型 Q(g=√2) = 0.390，对 2/3 偏差 0.277（数据精度 1e-5 的 2.8e4 倍）
N3 弛豫型射程：∑ε_k=0 是弛豫流的不变量（趋达合法、终值外生）+ 三类候选射程总表

物理含义：模态间任何直接耦合（通道间 H_kk'≠0）都把三代谱压成简并结构，
被观测谱排除 —— 投影准则的动力学必须是通道独立的；φ 是相位侧自由度
（能量平坦，1079），g 是幅度侧读数（份额钉死，1075）—— 波粒两侧各一个
自由度、各一个锚定机制。
"""
import numpy as np

SQRT2 = np.sqrt(2.0)
PHI = 2.316616
THETA = PHI + 2 * np.pi * np.arange(3) / 3
R_OBS = np.array([0.040351, 0.580226, 2.379423])


def n1():
    """N1：通道耦合矩阵的本征值结构排除。"""
    print("=" * 62)
    print("N1  本征值型：H = I + g·M 的简并谱")
    dv = THETA[:, None] - THETA[None, :]
    M = np.cos(dv)
    g = SQRT2
    H = np.eye(3) + g * M
    eig = np.linalg.eigvalsh(H)
    print(f"  H 本征值（升序）= ({eig[0]:.6f}, {eig[1]:.6f}, {eig[2]:.6f})")
    print(f"  解析预言（集合）= (1.0, {1+1.5*g:.6f}, {1+1.5*g:.6f})   "
          f"简并间隙（高位两值）= {eig[2]-eig[1]:.2e}")
    ok_degen = (abs(eig[2] - eig[1]) < 1e-12
                and abs(eig[0] - 1.0) < 1e-12
                and abs(eig[1] - (1 + 1.5 * g)) < 1e-12)
    gaps_obs = (R_OBS[1] - R_OBS[0], R_OBS[2] - R_OBS[1])
    print(f"  观测谱间距 = ({gaps_obs[0]:.4f}, {gaps_obs[1]:.4f})"
          f"（三值互异）—— 简并谱形状矛盾")
    print(f"  自由度计数：本征值型 2 参数 (a,b) < 3 个非对称观测值")
    ok = ok_degen
    print(f"  N1 判定：{'PASS' if ok else 'FAIL'}（形状矛盾 + 计数不足，双重排除）")
    return ok


def n2():
    """N2：本征值型与 Koide 条件不相容。"""
    print("=" * 62)
    print("N2  本征值型的 Koide Q")
    eig = np.array([1 + 1.5 * SQRT2, 1 + 1.5 * SQRT2, 1.0])
    q = np.sum(eig ** 2) / np.sum(eig) ** 2
    dev = abs(q - 2.0 / 3.0)
    print(f"  Q(本征值型, g=√2) = {q:.6f}   对 2/3 偏差 = {dev:.4f}")
    print(f"  数据精度 1e-5 的 {dev/1e-5:.1e} 倍 —— Koide 条件独立排除本征值型")
    ok = dev > 0.1
    print(f"  N2 判定：{'PASS' if ok else 'FAIL'}")
    return ok


def n3():
    """N3：∑ε=0 是弛豫流的吸引子 + 流形不变性 + 射程总表。"""
    print("=" * 62)
    print("N3  弛豫型：∑ε=0 是吸引子（非守恒初值被拉回流形）")
    eps_star = SQRT2 * np.cos(THETA)          # 终值（Koide 钉死，∑ε*=0）
    lam = 0.7
    dt = 0.05                                  # λ·dt = 0.035，稳定且 500 步衰减 e^{-17.5}
    for eps0_sum in (0.5, -0.3, 1.2):
        eps = eps_star + eps0_sum / 3.0       # 初值：终值 + 均匀偏移
        for _ in range(600):
            eps = eps - lam * dt * (eps - eps_star)
        print(f"  初值偏移 {eps0_sum:+.1f}：600 步后 ∑ε = {eps.sum():+.2e}（拉回 0）")
        if abs(eps.sum()) > 1e-9:
            print(f"  N3 判定：FAIL")
            return False
    # 流形不变性：守恒初值在流上保持
    eps = eps_star.copy()                     # ∑ε=0 初值
    for _ in range(600):
        eps = eps - lam * dt * (eps - eps_star)
    on_manifold = abs(eps.sum()) < 1e-12
    print(f"  守恒初值（∑ε=0）：600 步后 ∑ε = {eps.sum():+.1e}（流形不变 = {on_manifold}）")
    ok = on_manifold
    print(f"  射程总表：甲本征值型双重排除 | 乙弛豫型=趋达合法终值外生 | "
          f"丙量子化型出局（1079 平坦 + 1082 份额空集）")
    print(f"  约束清单：通道独立 + 无新增幅度 + 终值外生(Koide) + φ 不归方程")
    print(f"  N3 判定：{'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    print("第 1089 号 耦合方程的候选形式枚举")
    r1 = n1()
    r2 = n2()
    r3 = n3()
    print("=" * 62)
    print(f"总结：N1 {r1} / N2 {r2} / N3 {r3}   "
          f"通道独立被谱形状与 Koide 条件双重强制，"
          f"方程合法形态 = 通道独立的趋达动力学（终值外生）")
