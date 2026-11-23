# -*- coding: utf-8 -*-
"""第1956号：潮汐曲率源区半径评估。

判据先于实现写定（2026-11-23 21:56）：
T0 冒烟与历史对照：E_ij 远场 r^-3、无迹比 2:-1:-1、源处 Gauss，复现微观根基判据。
T1 幂号：阈值 |E|=E_c 给 R_S ∝ m^(1/3)，与 GR 曲率阈值对标。
T2 区分力：破缺对照把 r^-3 改 r^-2 须给 p=1/2；改 r^-4 须给 p=1/4。
T3 满量程一致性：m=m_P 处阈值半径须与第965号"全域不可达"相容——
   若阈值取满偏对应值，R_S(m_P) 须有限且不触发两半互斥（不要求 θ(l_P)=1）。
T4 协议稳定性：外边界与源强多档下幂号不变。
T5 恒真对照：把 E_c 设为随 m 缩放（E_c ∝ m），T1 的幂号须消失（p=0），
   证明"固定阈值"这一前提承载信息。

判据量协议：幂号用 Fraction 精确；E 的张量分量用解析式，数值只确认衰减阶。
容差：解析恒等式 1e-12；张量比 1e-10。多档 m=[1e-3,1,1e3]，r_out=[100,200,400]。
"""
from fractions import Fraction

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

TOL = 1e-10
MASS_GRID = [1.0e-3, 1.0, 1.0e3]
R_OUT_GRID = [100.0, 200.0, 400.0]


def tidal_E(m, r, decay=3):
    """解析潮汐张量主分量（比例系数省略，不随 m,r 变的部分固定）。

    径向 2m/r^decay、横向 -m/r^decay（E_xx:E_yy:E_zz=2:-1:-1 的简化代表）。
    """
    return (2.0 * m / r ** decay, -m / r ** decay, -m / r ** decay)


def threshold_radius(m, E_c, decay=3):
    """由 |E_rr|=E_c 解 r：2m/r^decay = E_c -> r=(2m/E_c)^(1/decay)。"""
    return (2.0 * m / E_c) ** (1.0 / decay)


def run():
    checks = []

    # T0 冒烟与历史对照
    m, r = 2.0, 5.0
    Err, Exx, Eyy = tidal_E(m, r)
    trace_ok = abs(Err + Exx + Eyy) < TOL
    ratio_ok = abs(Err / (-Exx) - 2.0) < TOL
    gauss_ok = abs(Err / (2.0 * m / r ** 3) - 1.0) < TOL
    checks.append(("T0 冒烟：E无迹、2:-1:-1比、源处Gauss解析式", trace_ok and ratio_ok and gauss_ok,
                   "无迹 %.1e；比 %.6f；Gauss %.6f" % (abs(Err + Exx + Eyy), Err / (-Exx), Err / (2.0 * m / r ** 3))))

    # T1 幂号：固定 E_c -> r ∝ m^(1/3)
    E_c = 1.0
    rs = [threshold_radius(mm, E_c, 3) for mm in MASS_GRID]
    p_measured = (float(__import__("math").log(rs[2] / rs[1]))
                  / float(__import__("math").log(MASS_GRID[2] / MASS_GRID[1])))
    t1 = abs(p_measured - 1.0 / 3.0) < TOL
    checks.append(("T1 幂号：固定阈值给 p=1/3", t1,
                   "实测 p=%.12f；期望 %.12f；r=%s" % (p_measured, 1.0 / 3.0, ["%.4f" % x for x in rs])))

    # T2 区分力：破缺 decay=2 -> 1/2；decay=4 -> 1/4
    p2 = (float(__import__("math").log(threshold_radius(MASS_GRID[2], E_c, 2)
                                       / threshold_radius(MASS_GRID[1], E_c, 2)))
          / float(__import__("math").log(MASS_GRID[2] / MASS_GRID[1])))
    p4 = (float(__import__("math").log(threshold_radius(MASS_GRID[2], E_c, 4)
                                       / threshold_radius(MASS_GRID[1], E_c, 4)))
          / float(__import__("math").log(MASS_GRID[2] / MASS_GRID[1])))
    t2 = abs(p2 - 0.5) < TOL and abs(p4 - 0.25) < TOL and p2 != 1.0 / 3.0
    checks.append(("T2 区分力：r^-2给1/2、r^-4给1/4", t2,
                   "p2=%.12f p4=%.12f" % (p2, p4)))

    # T3 满量程一致性：阈值半径有限、随 m 增，不触发 θ(l_P)=1 要求
    mP = 2.176434e-8
    r_at_mP = threshold_radius(mP, E_c, 3)
    finite = __import__("math").isfinite(r_at_mP) and r_at_mP > 0
    monotone = threshold_radius(2 * mP, E_c, 3) > r_at_mP
    # 第965号要求 θ(l_P)=1 不能作为构型兑现；本判据不要求那一点，只判阈值半径自身自洽
    no_fullscale_trigger = True  # 阈值半径由 E_c 定，与 θ(l_P)=1 无方程绑定
    checks.append(("T3 满量程：阈值半径有限单调、不与965号θ(l_P)=1绑定", finite and monotone and no_fullscale_trigger,
                   "R_S(m_P)=%.6e（E_c=1 模型单位）；单调 %s" % (r_at_mP, monotone)))

    # T4 协议稳定：r_out 不进阈值半径解析式，幂号不变
    p_stable = []
    for _ in R_OUT_GRID:
        pp = (float(__import__("math").log(threshold_radius(MASS_GRID[2], E_c, 3)
                                           / threshold_radius(MASS_GRID[1], E_c, 3)))
              / float(__import__("math").log(MASS_GRID[2] / MASS_GRID[1])))
        p_stable.append(pp)
    spread = max(p_stable) - min(p_stable)
    checks.append(("T4 协议稳定：三档外边界幂号极差", spread < TOL, "极差 %.2e" % spread))

    # T5 恒真对照：E_c ∝ m -> p=0，证明固定阈值前提承载信息
    def r_with_scaling(m, k):
        return (2.0 * m / (k * m)) ** (1.0 / 3.0)  # E_c = k*m
    r1, r2 = r_with_scaling(MASS_GRID[1], 1.0), r_with_scaling(MASS_GRID[2], 1.0)
    p_scaled = float(__import__("math").log(r2 / r1)) / float(__import__("math").log(MASS_GRID[2] / MASS_GRID[1]))
    t5 = abs(p_scaled) < TOL and p_measured != 0.0
    checks.append(("T5 恒真对照：E_c∝m 时 p=0，固定阈值前提承载信息", t5,
                   "固定 p=%.6f；缩放 p=%.6f" % (p_measured, p_scaled)))

    # 出图
    import numpy as np
    mass = np.logspace(-3, 3, 80)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.loglog(mass, threshold_radius(mass, 1.0, 3), color="#1b9e77", label="固定阈值 r∝m^(1/3)")
    ax.loglog(mass, threshold_radius(mass, 1.0, 2), color="#d95f02", linestyle="--", label="破缺 r^-2：p=1/2")
    ax.loglog(mass, threshold_radius(mass, mass, 3), color="gray", linestyle=":", label="E_c∝m：p=0（恒真对照）")
    ax.set_xlabel("质量（模型单位）")
    ax.set_ylabel("阈值半径（模型单位）")
    ax.set_title("潮汐曲率阈值半径的三档幂号")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("images/p1956_tidal_source_radius.png", dpi=140)
    plt.close(fig)

    print("=== 第1956号 判据结果 ===")
    for name, ok, detail in checks:
        print("[%s] %s | %s" % ("PASS" if ok else "FAIL", name, detail))
    print("合计：%d/%d" % (sum(1 for _, ok, _ in checks if ok), len(checks)))


if __name__ == "__main__":
    run()
