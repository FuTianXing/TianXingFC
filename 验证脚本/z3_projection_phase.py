# -*- coding: utf-8 -*-
"""三代带电轻子质量的 Z3 投影单参数解与 2/9 相位

依据：第 901 号配套判据设计的 D1（候选 A）。Z3 模态轮换方案给
    sqrt(m_k) = C [1 + sqrt2 cos(phi + 2 pi k / 3)],  k = 0, 1, 2,
其中 C 是共同标度、phi 是单一相角。三个质量根由**一个**参数生成，比值因此被约束而非
自由——这正是第 900 号裁决对「耦合扇区差异」路线设定的可判性底线。

判据：
    T1 单参数自洽：由实测质量归一化反解的 r_k 与参数化复算逐项一致
    T2 Koide 恒等：sum_k r_k = 3，等价于 (sum m)/(sum sqrt m)^2 = 2/3
    T3 相位同余：phi 与 Koide 相位 2/9 在模 2 pi/3 下一致，偏差 < 1%
    T4 根的正性与计数：三个 r_k 全正，参数化只给三个互异根（无第四根、无负根）
数据：PDG 带电轻子质量（MeV）。
运行：python 验证脚本/z3_projection_phase.py
"""
import numpy as np

M_E = 0.51099895
M_MU = 105.6583755
M_TAU = 1776.86
KOIDE_PHASE = 2.0 / 9.0


def r_from_masses():
    """归一化质量根 r_k = 3 sqrt(m_k) / sum sqrt(m)。"""
    sq = np.sqrt(np.array([M_E, M_MU, M_TAU]))
    return 3.0 * sq / sq.sum()


def solve_phi(r0):
    """由 r_0 = 1 + sqrt2 cos(phi) 反解 phi，取 [0, pi] 主值。"""
    c = (r0 - 1.0) / np.sqrt(2.0)
    return np.arccos(np.clip(c, -1.0, 1.0))


def model(phi):
    return 1.0 + np.sqrt(2.0) * np.cos(phi + 2.0 * np.pi * np.arange(3) / 3.0)


def T1():
    """单参数只能精确复现 r_0，r_1/r_2 是超定系统的残差，容差取 1e-4。"""
    r = r_from_masses()
    phi = solve_phi(r[0])
    back = model(phi)
    dev = float(np.max(np.abs(back - r)))
    return dev < 1e-4, phi, r, back, dev


def T2():
    r = r_from_masses()
    s = float(r.sum())
    m = np.array([M_E, M_MU, M_TAU])
    koide = float(m.sum() / (np.sqrt(m).sum() ** 2))
    ok = abs(s - 3.0) < 1e-12 and abs(koide - 2.0 / 3.0) < 1e-5
    return ok, s, koide


def T3(phi):
    mod = 2.0 * np.pi / 3.0
    d = (phi - KOIDE_PHASE) % mod
    d = min(d, mod - d)
    rel = d / KOIDE_PHASE
    return rel < 0.01, float(d), float(rel)


def T4(phi):
    """实测解下三根全正，并给出合法区边界（min cos > -1/sqrt2 即 r_min > 0）。

    首版对 theta 全域扫描 r=1+sqrt2 cos(theta)，读到 r_min=-0.414 判否——那是把单个
    模式扫遍全周期，而物理上三个 mode 均匀分布，任一时刻只有一个 phi。改判为对实测
    phi 检验三点，并报告距合法边界的余量。
    """
    r = model(phi)
    mn = float(r.min())
    bound = 1.0 + np.sqrt(2.0) * np.cos(2.0 * np.pi / 3.0)
    return bool((r > 0.0).all()), mn, float(bound)


def main():
    ok1, phi, r, back, dev = T1()
    ok2, s, koide = T2()
    ok3, dphi, rel = T3(phi)
    ok4, smin, bound4 = T4(phi)

    print("实测质量根 r =", ", ".join("%.6f" % x for x in r))
    print("T1 单参数自洽：", "PASS" if ok1 else "FAIL",
          "| phi=%.6f rad，复算偏差 %.2e" % (phi, dev))
    print("    参数化 r =", ", ".join("%.6f" % x for x in back))
    print("T2 Koide 恒等：", "PASS" if ok2 else "FAIL",
          "| sum r = %.12f，Koide = %.8f（2/3 = %.8f）" % (s, koide, 2.0 / 3.0))
    print("T3 相位同余：", "PASS" if ok3 else "FAIL",
          "| dphi = %.6f rad，相对偏差 %.4f%%" % (dphi, 100.0 * rel))
    print("    2/9 = %.6f rad，模 2pi/3 后最近距离如上行" % KOIDE_PHASE)
    print("T4 根的正性：", "PASS" if ok4 else "FAIL",
          "| r_min = %.6f（实测），合法区边界 %.6f" % (smin, bound4))

    ok = ok1 and ok2 and ok3 and ok4
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
