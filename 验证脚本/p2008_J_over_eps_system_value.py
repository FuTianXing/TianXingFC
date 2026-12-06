# -*- coding: utf-8 -*-
"""第 2008 号：J 比 eps 的体系定值轮。

判据（B1 至 B5）：
  B1 eps 项的体系对应物：相位模式的绝对基准势。体系内 $U(1)$ 整体平移是
     精确对称性（第 1445 号 U1 至 U4、第 1506 号），单站相位绝对值非动力学量
     ——该项无对应物，eps=0。
  B2 J 项的体系对应物：同一格点内部通道之间的异类耦合 kappa_phi（内部弹性），
     H_异类 = -hbar*kappa_phi*sum_{a<b} cos(theta^a-theta^b)（wiki/内部弹性）。
  B3 eps=0 时 E_bind = J*max sum cos > 0：可积 delta 给 J*E_edges，不可积 delta
     给 J*max sum cos（环路约束下均匀角）。束缚无条件成立。
  B4 第 2007 号的 c(delta) 表射程修正：那张表回答「若体系有相位绝对基准」的
     条件问题；体系内该假设不成立，故 c 表是条件性读数，不适用于体系。
  B5 结论：J/eps 不可定值（分母为零，不是小），复合体束缚无条件；S1 的
     「能量禁止」支被能量账排除（质子 938 MeV 对 e+ + pi0 约 135 MeV），
     稳定性只能落在拓扑禁止支（色禁闭的拓扑全息读法）。

数值部分：复跑第 2007 号的模型，取 eps=0 与 eps=1 对照，扫四档。
运行：python 验证脚本/p2008_J_over_eps_system_value.py
"""
import importlib.util
import os

ROOT = r"D:\software\TianXingFC"
P2007 = os.path.join(ROOT, "验证脚本", "p2007_composite_energy_anchor.py")

spec = importlib.util.spec_from_file_location("p2007", P2007)
p2007 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p2007)

import numpy as np


def main():
    print("=" * 72)
    print("第 2008 号  J/eps 的体系定值：eps 项的缺席与束缚无条件")
    print("=" * 72)

    cases = [
        ("同相", p2007.complete3(0.0, 0.0, 0.0)),
        ("等边", p2007.complete3(2 * np.pi / 3, 2 * np.pi / 3, 2 * np.pi / 3)),
        ("非等边", p2007.complete3(0.5, 1.0, -1.5)),
        ("不可积", p2007.complete3(np.pi, np.pi, np.pi)),
    ]

    print("\n--- 表 1  eps=1（第 2007 号口径）对照 ---")
    print("%-7s %-10s %-12s %-12s" % ("档位", "J", "E_bind(eps=1)", "E_bind(eps=0)"))
    for J in (0.5, 1.0, 10.0):
        for name, d in cases:
            b1, integ = p2007.bind_sign(d, J, eps=1.0)
            b0, _ = p2007.bind_sign(d, J, eps=0.0)
            print("%-7s %-10.2f %-12.4f %-12.4f" % (name, J, b1, b0))

    print("\n--- 表 2  eps=0 的束缚能是否恒正（判据 B3） ---")
    J_LIST = (0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 20.0)
    worst = None
    for name, d in cases:
        vals = [p2007.bind_sign(d, J, eps=0.0)[0] for J in J_LIST]
        print("%-7s E_bind: %s" % (name, " ".join("%.3e" % v for v in vals)))
        for v in vals:
            if worst is None or v < worst[0]:
                worst = (v, name)
    assert worst[0] > 0, "B3 判否：eps=0 下出现非正束缚能（%r）" % (worst,)
    print("最小 E_bind = %.3e（%s），全部为正" % (worst[0], worst[1]))

    print("\n--- 表 3  可积档的解析核对（E_bind 应等于 J*E_edges） ---")
    for name, d in cases[:3]:
        ok, th = p2007.is_integrable(d)
        assert ok
        for J in (0.1, 2.0):
            b, _ = p2007.bind_sign(d, J, eps=0.0)
            print("%-7s J=%-5.2f E_bind=%.6f  J*3=%.6f  差=%.2e" % (
                name, J, b, 3 * J, abs(b - 3 * J)))
            assert abs(b - 3 * J) < 1e-9

    print("\n--- 表 4  不可积档的饱和值（E_bind/J 应等于环路均匀角下的 max sum cos） ---")
    d_bad = p2007.complete3(np.pi, np.pi, np.pi)
    ok, _ = p2007.is_integrable(d_bad)
    assert not ok
    for J in (1.0, 5.0):
        b, _ = p2007.bind_sign(d_bad, J, eps=0.0)
        print("不可积 J=%.1f E_bind/J=%.4f（解析 3cos(pi/3)=1.5）" % (J, b / J))

    print("\n--- 能量账（B5，外部观测，非本轮新算） ---")
    print("m_p = 938.272 MeV，m_e + m_pi0 = 0.511 + 134.977 = 135.488 MeV -> 分解后能量降低 802.8 MeV")

    print("\n结论：eps 项在体系内无对应物（U(1) 整体平移精确对称），J/eps 的分母为零而非小值；")
    print("eps=0 下束缚对全部四档无条件成立。第 2007 号的 c(delta) 表因此降为条件性读数——")
    print("它回答的是「若体系有相位绝对基准」的问题。S1 的能量禁止支被能量账排除，")
    print("稳定性只能落在拓扑禁止支（色禁闭的拓扑全息读法）。")


if __name__ == "__main__":
    main()
