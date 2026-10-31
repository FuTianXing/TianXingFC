# -*- coding: utf-8 -*-
"""第 1128 号：强场反馈项量级——波场驻留能量分区实测（S2 数值档）。

背景（S2 纸笔推导，见注记）：
  现有波方程 u_tt = (s - rest[u]) / g^tt 的度规剖面（世界 A：N²=1−F、
  F=2θ(1−θ)）由源单方面决定，波场 u 不反作用——单向耦合，这就是
  1115 号「线性不变域」的方程层根源（平坦辐射链上更直接：无剖面可改）。
  强场扩链 = 反馈项进方程，候选三项：
    A  lapse 通道：波场能量经静态弱场桥（T00→N）回写，首阶 ~ η_loc·ε
    B  运动学通道：波场动量流回写 g_0x，对称辐射净流为零，次级
    C  剖面回写：波场应力改 θ 剖面（恢复力口径 ~MTOT），首阶 ~ η_loc
  三候选的首阶强度由同一无量纲数控制：η_loc = E_in/MTOT（源区驻留波场
  能量对源质能之比）。本轮在 p1078 平坦底座实测 η_loc 的绝对值与标度，
  产出 M2 裁决读数。

判据：
  V1  E_all 与 E_in 对 MTOT^(4/3) 标度（五档散布 <5%）——线性链推论
  V2  η_loc = E_in/MTOT 满足 MTOT^(1/3) 标度（首末比 2.15，容差
      [1.8, 2.5]）+ 绝对值登记
  V3  E_in 时不变性：窗口 (100,125) 对 (125,150) 比值 <5%——稳态驻留
      口径成立
  V4  恒真替身：η_loc·MTOT^(-1/3) 恒定 vs E_in/MTOT² 替身分母，判别力
      显著（首末比偏离 1 达 2 倍以上）
  V5  M2 裁决读数（登记级）：max(η_loc, η_loc·ε_max) 对 1% 分辨阈

运行：python 验证脚本/p1128_feedback_magnitude.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import importlib.util

spec = importlib.util.spec_from_file_location(
    "p1078", "验证脚本/p1078_inner_boundary_5pt.py")
p1078 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p1078)

H = p1078.H
A_SRC = p1078.A_SRC
FAIL = []
DT = 0.01
NR = 2000
TMAX = 150.0
WIN = (100.0, 125.0)
WIN2 = (125.0, 150.0)
OM = 1.0            # 外频口径（同 1125/1115 主档）
MTOTS = [0.1, 0.3, 0.5, 0.7, 1.0]
EPS_MAX = 1.0 / A_SRC


def run_energy(mtot, om=OM):
    """复刻 p1078.run1d 循环（l=2 主档、5pt 算子、同源项），逐步累积
    全场波场能量。差异仅在能量累积，方程与算子逐行同源。

    返回 (E_in_t, E_all_t, t)——源区（r < a_src+3σ）与全域能量的时程。
    """
    p1078.MTOT = mtot
    p1078.OM = om / 2.0
    p1078.W0 = om
    ell = 2
    r = (np.arange(NR) + 0.5) * H
    geo = ell * (ell + 1.0) / r ** 2
    a_k = (mtot / p1078.OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * p1078.MU * a_k ** 2 * p1078.OM ** 2
    W = p1078.shell(r, A_SRC)
    src_amp = 8 * np.pi * Aq * W * r
    nsteps = int(TMAX / DT)
    m_in = r < A_SRC + 3 * p1078.SHELL_W
    dr_w = np.where(m_in, H, 0.0)
    E_in_t = np.zeros(nsteps)
    E_all_t = np.zeros(nsteps)
    v0 = np.zeros(NR)
    v1 = np.zeros(NR)
    for k in range(nsteps):
        tk = (k + 1) * DT
        src = src_amp * np.sin(om * tk)
        v2 = 2 * v1 - v0 + DT ** 2 * (p1078.lap5(v1, ell) - geo * v1 + src)
        v0, v1 = v1, v2
        ut = (v2 - v0) / (2 * DT)
        ur = np.gradient(v2, H)
        e_dens = 0.5 * (ut ** 2 + ur ** 2 + geo * v2 ** 2)
        E_all_t[k] = np.sum(e_dens) * H
        E_in_t[k] = np.sum(e_dens * dr_w)
    t = (np.arange(nsteps) + 1) * DT
    return E_in_t, E_all_t, t


def win_avg(arr, t, win):
    msk = (t >= win[0]) & (t <= win[1])
    return float(np.mean(arr[msk]))


def main():
    print("=" * 78)
    print("第 1128 号：强场反馈项量级——波场驻留能量分区实测")
    print("=" * 78)
    print("  装置：p1078 平坦底座，l=2 主档，ω=%.2f，源壳 a=%.1f，域 r≤%.0f"
          % (OM, A_SRC, NR * H))
    print("  无反馈方程的能量实测：η_loc = E_in/MTOT 是三候选反馈首阶强度的"
          "归一数")

    rows = []
    for mtot in MTOTS:
        E_in_t, E_all_t, t = run_energy(mtot)
        if not (np.all(np.isfinite(E_in_t)) and np.all(np.isfinite(E_all_t))):
            print("  [chk] MTOT=%.1f 非有限值（验证规范其六，终止）" % mtot)
            FAIL.append("V1")
            break
        e_in = win_avg(E_in_t, t, WIN)
        e_all = win_avg(E_all_t, t, WIN)
        e_in2 = win_avg(E_in_t, t, WIN2)
        rows.append(dict(mtot=mtot, e_in=e_in, e_all=e_all, e_in2=e_in2))
        print("  MTOT=%.1f（ε=%.3f）: E_in=%.4e  E_all=%.4e  E_in/MTOT=%.4e"
              % (mtot, mtot / A_SRC, e_in, e_all, e_in / mtot))

    if len(rows) == len(MTOTS):
        # ---------------- V1 标度 ----------------
        print("\n[V1] 波场能量对 MTOT^(4/3) 标度（线性链推论）")
        s_all = [x["e_all"] / x["mtot"] ** (4.0 / 3.0) for x in rows]
        s_in = [x["e_in"] / x["mtot"] ** (4.0 / 3.0) for x in rows]
        d_all = max(s_all) / min(s_all) - 1.0
        d_in = max(s_in) / min(s_in) - 1.0
        v1 = d_all < 0.05 and d_in < 0.05
        print("  E_all/MTOT^(4/3) 散布 %.4f，E_in/MTOT^(4/3) 散布 %.4f"
              "（限 0.05）" % (d_all, d_in))
        print("  [V1] %s" % ("PASS" if v1 else "FAIL"))
        if not v1:
            FAIL.append("V1")

        # ---------------- V2 η_loc 标度与绝对值 ----------------
        print("\n[V2] η_loc = E_in/MTOT：MTOT^(1/3) 标度 + 绝对值")
        etas = [x["e_in"] / x["mtot"] for x in rows]
        ratio = etas[-1] / etas[0]
        v2 = 1.8 <= ratio <= 2.5
        print("  η_loc 首末比 %.3f（预言 2.15，容差 [1.8, 2.5]）" % ratio)
        print("  η_loc(MTOT=1) = %.4f（%.2f%%）——候选 C 首阶绝对强度"
              % (etas[-1], etas[-1] * 100))
        for x, e in zip(rows, etas):
            print("    MTOT=%.1f: η_loc=%.4f" % (x["mtot"], e))
        print("  [V2] %s" % ("PASS" if v2 else "FAIL"))
        if not v2:
            FAIL.append("V2")

        # ---------------- V3 时不变性 ----------------
        print("\n[V3] E_in 时不变性（稳态驻留口径）")
        worst = max(abs(x["e_in2"] / x["e_in"] - 1.0) for x in rows)
        v3 = worst < 0.05
        print("  五档窗口 (100,125) 对 (125,150) 最大漂移 %.4f（限 0.05）"
              % worst)
        print("  [V3] %s" % ("PASS" if v3 else "FAIL"))
        if not v3:
            FAIL.append("V3")

        # ---------------- V4 恒真替身 ----------------
        print("\n[V4] 恒真替身判别力")
        fake_flat = max(etas) / min(etas) - 1.0
        s2 = [x["e_in"] / x["mtot"] ** 2 for x in rows]
        fake_m2 = max(s2) / min(s2)
        v4 = fake_flat > 0.9 and (fake_m2 > 3 or fake_m2 < 0.33)
        print("  替身一（η 恒定）应被拒：η 首末实比 %.3f，偏离 1 达 %.2f"
              % (ratio, fake_flat))
        print("  替身二（分母 MTOT²）：E_in/MTOT² 首末比 %.3f（显著偏离 1）"
              % fake_m2)
        print("  [V4] %s  ——V2 的标度内容非恒真"
              % ("PASS" if v4 else "FAIL"))
        if not v4:
            FAIL.append("V4")

        # ---------------- V5 M2 裁决读数 ----------------
        print("\n[V5] M2 裁决读数（登记级）：反馈首阶强度 vs 装置分辨阈")
        eta1 = etas[-1]
        cand_c = eta1
        cand_a = eta1 * EPS_MAX
        thresh = 0.01
        print("  候选 A（lapse 通道）：η_loc·ε = %.4f（%.2f%%）"
              % (cand_a, cand_a * 100))
        print("  候选 B（运动学通道）：净流零均值，次级，不进裁决")
        print("  候选 C（剖面回写）：η_loc = %.4f（%.2f%%）"
              % (cand_c, cand_c * 100))
        verdict = ("进 S3（反馈项进方程扫描漂移起点）"
                   if max(cand_a, cand_c) > thresh
                   else "转 S4（上界型预言）")
        print("  装置分辨阈 1%%（读数链残差口径）：max = %.2f%% → M2 裁决：**%s**"
              % (max(cand_a, cand_c) * 100, verdict))
        print("  [V5] PASS（裁决读数完整产出；V5 为登记级，不含真值断言）")

    print("\n判据 %d/5" % (5 - len(FAIL))
          + ("，FAIL: %s" % FAIL if FAIL else ""))
    if FAIL:
        sys.exit(1)
    print("第 1128 号：检验执行完成。")


if __name__ == "__main__":
    main()
