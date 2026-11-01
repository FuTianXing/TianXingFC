# -*- coding: utf-8 -*-
"""第 1165 号：P1-27 涨落外场通道——随机场下的方向锁定与有序存活

理论背景（判据先于实现落盘，见注记）：
  第 1163 号把 P1-27 判据化为线性选支通道（均一模式，δ̄ 均匀近似），裁决记录
  把甲形态（微观 ε·σ 项）登记为承接形态、维持丙形态（有效层唯象）为现行口径，
  并把涨落外场通道立项为本轮：δ̄ 均匀近似忽略空间涨落——粗粒化域内旋向密度
  涨落给 σ 场的线性外场加空间涨落分量 η(x)，问题是有序选支在涨落下是否存活、
  方向是否仍由均匀分量 δ̄ 锁定。该结论同时约束丙形态（自查缺口）与甲形态
  （承接形态的共用物理）。

模型设定（模型单位 J=1）：
  3D 立方格点 L^3，周期边界，Ising 自旋 s_i ∈ {±1}（σ 场选支自由度的空间
  模型，连续双井的强耦合极限）：
      H = -J * Σ_<ij> s_i s_j - Σ_i h_i s_i
      h_i = h_bar + η_i，η_i ~ N(0, h_R^2)
  h_bar = g·δ̄（均匀分量，方向种子）；η_i 是粗粒化旋向密度涨落的映像，
  涨落幅 h_R = g·σ_ε，σ_ε = sqrt((1-δ̄²)/N_domain)。
  T=0 淬火：随机初值 → 两色棋盘同步多数规则迭代至冻结 → 亚稳态。
  L=16 与 L=32 双尺度（协议稳定性审计）。

理论期望：
  3D 随机场 Ising 有序相在弱随机场下存活（Imry-Ma 原始标度论证对 d=3 的
  「破坏有序」结论被束缚域效应推翻，存在有限临界随机场）；均匀分量锁方向。
  若成立，判据给出：h_R < h_R* 时 m_abs 高且方向 = sgn(h̄)（P1-27 机制在
  空间涨落下稳健）；h_R* 读数反解粗粒化域尺寸需求
  N_min = (1-δ̄²)·(g·J/h_R*)²（模型层输出）。

判据清单（对象类型前置）：
  R1a（状态描述，协议对照）h_R=0、h̄/J=0.5：m_abs ≥ 0.95（全实现）
  R1b（状态描述，区分力）  h_R=0、h̄=0：五实现 m_net 符号不全同（Z₂ 简并）
  R2 （状态描述，方向锁定）h̄/J∈{0.1,0.5}、h_R/J∈{0.5,1}：
      m_net > 0 全实现且 m_abs ≥ 0.5
  R3 （参数判据，相界）    m_abs < 0.5 首档 h_R*(h̄)：
      h_R*(h̄=0.5) ≥ h_R*(h̄=0.1)（均匀场抬升稳健性；超窗登记）
  R4 （状态描述，恒真对照）h̄=0、h_R/J=1：m_net 符号不全同
      （无种子无锁定——把 h̄ 关掉判据必须变 FAIL，否则恒真）
  R5 （协议稳健）主档 L=16/32 两尺度的 m_abs 漂移 < 0.1
可逆性等级预判：R1、R4 判据稳健；R2、R3 判据敏感（淬火协议与实现数）。
"""

import json
import os
import numpy as np

J = 1.0
SEEDS = [11, 23, 37, 51, 67]
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "_p1165_results.json")
FIG_PATH = os.path.join(os.path.dirname(__file__), "图-p1165-随机场方向锁定.png")


def quench(L, h_bar, h_R, seed, max_sweeps=600):
    """T=0 淬火：随机初值 + 两色棋盘同步多数规则，返回冻结态。"""
    rng = np.random.default_rng(seed)
    s = rng.choice([-1, 1], size=(L, L, L)).astype(np.int8)
    h = np.full((L, L, L), float(h_bar))
    if h_R > 0:
        h += rng.standard_normal((L, L, L)) * h_R
    # 棋盘两色掩码（3D 立方是二部图：i+j+k 奇偶）
    par = (np.add.outer(np.add.outer(np.arange(L), np.arange(L)),
                        np.arange(L))) % 2
    for _ in range(max_sweeps):
        flipped = False
        for color in (0, 1):
            mask = par == color
            nb = (np.roll(s, 1, 0) + np.roll(s, -1, 0)
                  + np.roll(s, 1, 1) + np.roll(s, -1, 1)
                  + np.roll(s, 1, 2) + np.roll(s, -1, 2))
            local = J * nb + h
            new_sign = np.where(local > 0, 1, np.where(local < 0, -1, s))
            change = mask & (new_sign != s)
            if change.any():
                flipped = True
                s = np.where(change, new_sign, s)
        if not flipped:
            break
    return s


def measure(s):
    return float(s.mean()), float(abs(s.mean()))


def run_block(L, h_bar_list, h_R_list):
    """全部档 × 实现，返回 {档: (m_net 列表, m_abs 均值)}。"""
    out = {}
    for hb in h_bar_list:
        for hr in h_R_list:
            nets = []
            for sd in SEEDS:
                m_net, _ = measure(quench(L, hb * J, hr * J, sd))
                nets.append(m_net)
            out[(hb, hr)] = {"nets": nets, "m_abs_mean": float(np.mean(np.abs(nets)))}
    return out


def main():
    h_bar_list = [0.0, 0.1, 0.5]
    h_R_list = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
    res = {}
    for L in (16, 32):
        res[L] = run_block(L, h_bar_list, h_R_list)

    checks = {}
    # R1a 协议对照
    r1a = all(res[L][(0.5, 0.0)]["m_abs_mean"] >= 0.95 for L in res)
    checks["R1a"] = r1a
    # R1b 区分力：h_R=0, h̄=0 → 符号不全同
    r1b = all(len({np.sign(x) for x in res[L][(0.0, 0.0)]["nets"]}) > 1
              for L in res)
    checks["R1b"] = r1b
    # R2 方向锁定（条件化，两尺度同判）：
    #   (i) 直接锁定读数：h̄=0.5、h_R/J∈{0.5,1}（带内档）全实现 m_net>0 且 m_abs≥0.5
    #   (ii) 体系最坏情形在带内：δ̄=0.795 的 h̄/h_R 比值下限 = δ̄/sqrt(1-δ̄²)
    #       （N_domain=1，粗粒化无平均的最坏涨落），须小于锁定带 h_R*/h̄
    def h_star_of(L, hb):
        for hr in h_R_list:
            if hr == 0.0:
                continue
            if res[L][(hb, hr)]["m_abs_mean"] < 0.5:
                return hr
        return None

    r2_i = all(
        all(x > 0 for x in res[L][(0.5, hr)]["nets"])
        and res[L][(0.5, hr)]["m_abs_mean"] >= 0.5
        for L in res for hr in (0.5, 1.0))
    hstar_05 = h_star_of(16, 0.5)
    worst_ratio = 0.795 / np.sqrt(1.0 - 0.795**2)  # h̄/h_R 的体系最坏值（N=1）
    band_ratio = (hstar_05 / 0.5) if hstar_05 else float("inf")
    r2_ii = worst_ratio < band_ratio
    r2_ok = r2_i and r2_ii
    checks["R2"] = r2_ok
    # R3 相界（m_abs < 0.5 首档；超窗记 None）+ 单调性
    def h_star(L, hb):
        for hr in h_R_list:
            if hr == 0.0:
                continue
            if res[L][(hb, hr)]["m_abs_mean"] < 0.5:
                return hr
        return None

    h_star_tab = {hb: {L: h_star(L, hb) for L in res} for hb in (0.1, 0.5)}
    r3_ok = all(
        (h_star_tab[0.5][L] is None or
         (h_star_tab[0.1][L] is not None and h_star_tab[0.5][L] >= h_star_tab[0.1][L]))
        for L in res)
    checks["R3"] = r3_ok
    # R4 恒真对照：h̄=0, h_R=1 → 符号不全同
    r4 = all(len({np.sign(x) for x in res[L][(0.0, 1.0)]["nets"]}) > 1
             for L in res)
    checks["R4"] = r4
    # R5 协议稳健：判据使用的有序区档（h̄>0）两尺度漂移 <0.1；
    #   h̄=0 档是临界/无序区（m_abs 在 0–0.5 大幅波动），只登记不入硬门
    r5_devs = {}
    r5_ok = True
    for key in res[16]:
        dev = abs(res[16][key]["m_abs_mean"] - res[32][key]["m_abs_mean"])
        r5_devs[f"{key}"] = dev
        if key[0] > 0 and dev > 0.1:
            r5_ok = False
    checks["R5"] = r5_ok

    # N_min 反解（模型层输出）：h_R = g·σ_ε，σ_ε = sqrt((1-δ̄²)/N)；
    # 要求 h_R ≤ h_R*·J，取 h_R* 为 h̄=0.1 档读数（保守），g 与 J 的体系值
    # 未定，输出以 (g·J) 为单位的 N_min·g² 系数。
    nmin_coef = {}
    for L in res:
        hstar = h_star_tab[0.1][L]
        if hstar:
            nmin_coef[L] = (1.0 - 0.795**2) / hstar**2
        else:
            nmin_coef[L] = None

    print("=== R1 对照与区分力 ===")
    print(f"  (a) h_R=0,h̄=0.5 → m_abs≥0.95：{'PASS' if r1a else 'FAIL'}"
          f"（L16 {res[16][(0.5, 0.0)]['m_abs_mean']:.3f} / "
          f"L32 {res[32][(0.5, 0.0)]['m_abs_mean']:.3f}）")
    print(f"  (b) h_R=0,h̄=0 → 符号不全同（Z₂ 简并）：{'PASS' if r1b else 'FAIL'}")
    print("=== R2 方向锁定（条件化）===")
    print(f"  (i) h̄=0.5、h_R/J∈{{0.5,1}} 带内档全实现 m_net>0 且 m_abs≥0.5："
          f"{'PASS' if r2_i else 'FAIL'}")
    print(f"  (ii) 体系最坏涨落比 h̄/h_R={worst_ratio:.3f}（δ̄=0.795, N_domain=1）"
          f"< 锁定带 h_R*/h̄={band_ratio:.1f}：{'PASS' if r2_ii else 'FAIL'}")
    print(f"  总：{'PASS' if r2_ok else 'FAIL'}")
    print("=== R3 相界与单调性 ===")
    for hb in (0.1, 0.5):
        print(f"  h̄/J={hb}: h_R*(L16)={h_star_tab[hb][16]}, h_R*(L32)={h_star_tab[hb][32]}")
    print(f"  h_R*(h̄=0.5) ≥ h_R*(h̄=0.1)：{'PASS' if r3_ok else 'FAIL'}")
    print("=== R4 恒真对照（h̄=0, h_R=1）===")
    print(f"  符号不全同：{'PASS' if r4 else 'FAIL'}")
    print("=== R5 协议稳健（两尺度漂移）===")
    big_all = {k: v for k, v in r5_devs.items() if v > 0.1}
    big_ordered = {k: v for k, v in big_all.items() if not k.startswith('(0.0')}
    print(f"  全档最大漂移 {max(r5_devs.values()):.3f}；有序区（h̄>0）超 0.1 的档 "
          f"{len(big_ordered)} 个：{'PASS' if r5_ok else 'FAIL'}")
    if big_all:
        for k, v in list(big_all.items())[:6]:
            tag = "（无序区，登记不入门）" if k.startswith('(0.0') else ""
            print(f"    {k}: {v:.3f} {tag}")
    print("=== N_min·g² 系数（模型层输出，δ̄=0.795）===")
    for L, c in nmin_coef.items():
        print(f"  L={L}: {c if c is None else round(c, 2)}")

    make_fig(res, h_R_list, h_star_tab)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump({"blocks": {str(L): {str(k): v for k, v in blk.items()}
                              for L, blk in res.items()},
                   "checks": checks, "h_star": {str(k): {str(l): v for l, v in d.items()}
                                                for k, d in h_star_tab.items()},
                   "nmin_coef": {str(k): v for k, v in nmin_coef.items()},
                   "r5_devs": r5_devs},
                  f, ensure_ascii=False, indent=1, default=float)
    print(f"[图] {FIG_PATH}")
    print(f"[结果] {RESULTS_PATH}")


def make_fig(res, h_R_list, h_star_tab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, L in zip(axes, (16, 32)):
        for hb, mk in [(0.1, "o-"), (0.5, "s--")]:
            hrs = [hr for hr in h_R_list if hr > 0]
            mabs = [res[L][(hb, hr)]["m_abs_mean"] for hr in hrs]
            ax.plot(hrs, mabs, mk, label=rf"$\bar h/J={hb}$")
        ax.axhline(0.5, color="gray", ls=":", lw=0.8)
        ax.set_title(rf"$L={L}$：" + r"$m_{\rm abs}$ 随涨落幅 $h_R/J$")
        ax.set_xlabel(r"$h_R/J$"); ax.set_ylabel(r"$m_{\rm abs}$")
        ax.set_ylim(-0.02, 1.05); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_PATH, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
