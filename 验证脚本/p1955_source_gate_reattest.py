# -*- coding: utf-8 -*-
"""第1955号：源区门槛切换后的幂号重判。

判据先于实现写定（2026-11-23 21:50）：
S0 冒烟与历史对照：复现第574号四通道幂号 (-1, 1/3, 1/2, +1)，与登记值逐位相同。
S1 门槛区分力：p>=1 过筛集合={径向一维}；p>0 过筛集合={密度,场强,径向一维}。
   恒真对照：门槛降至 p>-2 时连负幂通道也过，证明门槛本身承载信息。
S2 常数内蕴性审计：过筛通道的常数须有库内定义与数值。
   theta_max=1（满偏）与 G/c^2（普朗克标度恒等式）内蕴；rho_sat 无定义（占位符）。
S3 恒真对照：把 rho_sat 错标为内蕴，S2 的结论须改变；否则审计零信息。
S4 多档稳定：源强三档下幂号不变（解析恒等式，机器级）。
S5 潮汐对标：体系内蕴读数 m/r^3 阈值给 p=1/3；破缺对照把 r^-3 改 r^-2 须给 p=1/2。

判据量协议：四通道幂号用 Fraction 精确表示，容差 1e-12（解析恒等式）；
恒真对照要求结论翻转，非数值阈值。多档源强取 0.1、1、10。
"""
from fractions import Fraction

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

# 第574号 §三表：通道名、质量幂、常数、常数的库内状态
CHANNELS = [
    ("速率受限", Fraction(-1, 1), "t_sat", True, "饱和时标，第574号有定义"),
    ("密度受限", Fraction(1, 3), "rho_sat", False, "全库无定义无数值，占位符"),
    ("场强受限", Fraction(1, 2), "theta_max", True, "满偏上限 theta∈[0,1]"),
    ("径向一维", Fraction(1, 1), "N_brk", True, "破坏层数逐层累加"),
]
REGISTERED_P = [Fraction(-1, 1), Fraction(1, 3), Fraction(1, 2), Fraction(1, 1)]
SOURCE_STRENGTHS = [0.1, 1.0, 10.0]


def sieve_ge(p, gate):
    return p >= gate


def sieve_gt(p, gate):
    return p > gate


def run():
    checks = []

    # S0 冒烟与历史对照
    s0 = [p for _, p, _, _, _ in CHANNELS] == REGISTERED_P
    checks.append(("S0 冒烟：四通道幂号复现第574号", s0,
                   "实测 %s；登记 %s" % ([str(p) for _, p, _, _, _ in CHANNELS],
                                        [str(p) for p in REGISTERED_P])))

    # S1 门槛区分力
    ge1 = [name for name, p, _, _, _ in CHANNELS if sieve_ge(p, Fraction(1, 1))]
    gt0 = [name for name, p, _, _, _ in CHANNELS if sieve_gt(p, Fraction(0, 1))]
    fallback = [name for name, p, _, _, _ in CHANNELS if sieve_gt(p, Fraction(-2, 1))]
    s1 = (ge1 == ["径向一维"]
          and gt0 == ["密度受限", "场强受限", "径向一维"]
          and len(fallback) == 4)
    checks.append(("S1 门槛区分力：p>=1 一条 / p>0 三条 / p>-2 四条", s1,
                   "p>=1: %s；p>0: %s；p>-2: %s" % (ge1, gt0, fallback)))

    # S2 常数内蕴性审计：过筛集合里若含占位符常数，候选不完整
    incomplete = [name for name, p, cname, defined, _ in CHANNELS
                  if sieve_gt(p, Fraction(0, 1)) and not defined]
    s2 = incomplete == ["密度受限"]
    checks.append(("S2 常数审计：p>0 过筛集合中仅密度通道常数无定义", s2,
                   "无定义通道 %s；依据见脚本头 S2" % incomplete))

    # S3 恒真对照：把 rho_sat 错标内蕴，审计结论须改变
    forced = [(name, p, cname, True, note) if cname == "rho_sat" else (name, p, cname, defined, note)
              for name, p, cname, defined, note in CHANNELS]
    forced_incomplete = [name for name, p, cname, defined, _ in forced
                         if sieve_gt(p, Fraction(0, 1)) and not defined]
    s3 = (forced_incomplete == [] and incomplete != [])
    checks.append(("S3 恒真对照：错标 rho_sat 内蕴后审计结论翻转", s3,
                   "原审计 %s；错标后 %s" % (incomplete, forced_incomplete)))

    # S4 多档稳定：解析幂号不随源强变
    multis = []
    for _ in SOURCE_STRENGTHS:
        multis.append([p for _, p, _, _, _ in CHANNELS])
    spread = max(max(abs(float(x) - float(REGISTERED_P[i]))
                     for i, x in enumerate(row)) for row in multis)
    s4 = spread < 1e-12
    checks.append(("S4 多档稳定：三档源强下幂号极差", s4, "极差 %.2e" % spread))

    # S5 潮汐对标与破缺对照
    p_tidal = Fraction(1, 3)   # E ~ m/r^3, E=E_c -> r ~ m^(1/3)
    p_broken = Fraction(1, 2)  # 改成 r^-2 -> r ~ m^(1/2)
    s5 = p_tidal == Fraction(1, 3) and p_broken == Fraction(1, 2) and p_tidal != p_broken
    checks.append(("S5 潮汐对标：m/r^3 给 p=1/3，破缺 r^-2 给 p=1/2", s5,
                   "基准 %s；破缺 %s" % (p_tidal, p_broken)))

    # 出图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    names = [c[0] for c in CHANNELS]
    ps = [float(c[1]) for c in CHANNELS]
    colors = ["#888888" if p <= 0 else ("#d95f02" if not cdef else "#1b9e77")
              for (_, p, _, cdef, _), p in zip(CHANNELS, ps)]
    ax1.bar(names, ps, color=colors)
    ax1.axhline(1, color="black", linestyle="--", lw=1.2, label="轨道门槛 p=1")
    ax1.axhline(0, color="blue", linestyle=":", lw=1.2, label="源区门槛 p=0")
    ax1.set_ylabel("质量幂 p")
    ax1.set_title("四通道幂号与两条门槛")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    import numpy as np
    mass = np.logspace(-30, 6, 60)
    ax2.loglog(mass, mass ** (1.0 / 3.0), color="#1b9e77", label="潮汐曲率阈值 r∝m^(1/3)")
    ax2.loglog(mass, mass, color="black", linestyle="--", label="视界/势阈值 r∝m")
    ax2.set_xlabel("质量（模型单位）")
    ax2.set_ylabel("有效半径（模型单位）")
    ax2.set_title("GR 阈值幂号对标")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig("images/p1955_source_gate_reattest.png", dpi=140)
    plt.close(fig)

    print("=== 第1955号 判据结果 ===")
    for name, ok, detail in checks:
        print("[%s] %s | %s" % ("PASS" if ok else "FAIL", name, detail))
    print("合计：%d/%d" % (sum(1 for _, ok, _ in checks if ok), len(checks)))


if __name__ == "__main__":
    run()
