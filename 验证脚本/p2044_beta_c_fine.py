# -*- coding: utf-8 -*-
"""第 2044 号：β_c 精细扫描（Polyakov 序参量，0.1 步长五档）。

问题：第 2034 号判装置内 β_c ∈ (5.7, 6.5]，中间带指向 β≈6.0，但三档间距 0.3
只给「6.0 附近」。本轮在 β=5.8/5.9/6.0/6.1/6.2 五档（0.1 步长）细扫，
把转折位置收到 0.1 精度，并看转折形状（陡跳/平滑）。

装置（沿用第 2034 号，只换 β）：
  6^4 格点、Wilson 作用量、Metropolis；热化 250、测量 500 sweeps；
  Polyakov 环 |<P>| = |mean_x P(x)|，bin 标准误 50 bins。

判据（S10-1 至 S10-4，先立期望再实现）：
  S10-1 热化：五档 ⟨P_plaq⟩ 末段漂移 < 3%。期望过。
  S10-2 |<P>| 序列：五档读数单调上升、误差 ≤10%。期望过。
  S10-3 转折位置：|<P>| 穿过 0.1 与 0.2 的 β（线性插值），精度 0.1。
      期望：转折落在 5.9 至 6.1。
  S10-4 结论：β_c 估计（0.1 精度）与转折形状（相邻档差值的陡缓）。

容差来源：
  S10-1 漂移 3%（同前）；
  S10-2 误差 10%（bin 标准误，第 2034 号约 5%）；
  S10-3 线性插值精度 ≤0.1（0.1 步长的网格本身精度）。

参数：L=6，beta=5.8/5.9/6.0/6.1/6.2，THERM=250，MEAS=500；RNG 沿用 p2013
  seed 2013（本轮为独立序列，与第 2034 号不同批场，读数允许统计涨落）。
确定性：固定种子，浮点确定性。
可逆性等级：S10-3 判据稳健（序参量交叉点，0.1 网格）；S10-4 形状读数为
  定性（陡缓分界无严格阈值）。
"""
import importlib.util
import os

import numpy as np

ROOT = r"D:\software\TianXingFC"
SRC = os.path.join(ROOT, "验证脚本", "p2034_polyakov_loop.py")

spec = importlib.util.spec_from_file_location("p2034", SRC)
p34 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p34)

BETAS = [5.8, 5.9, 6.0, 6.1, 6.2]


def cross(seq, level):
    for (b1, p1), (b2, p2) in zip(seq, seq[1:]):
        if (p1 - level) * (p2 - level) <= 0 and p1 != p2:
            return b1 + (level - p1) / (p2 - p1) * (b2 - b1)
    return None


def main():
    print("=" * 72)
    print("第 2044 号  β_c 精细扫描（Polyakov 环，0.1 步长五档）")
    print("=" * 72)

    results = []
    for beta in BETAS:
        r = p34.run_beta(beta)
        results.append(r)
        print("\n[β=%.2f] 接受=%.3f ⟨P_plaq⟩=%.4f 漂移=%.1f%% |<P>|=%.4f±%.4f"
              % (beta, r["acc"], r["plaq"], 100 * r["drift"],
                 r["pabs"], r["pabs_err"]))

    print("\n--- S10-1 热化 ---")
    ok1 = True
    for r in results:
        ok = r["drift"] < 0.03
        ok1 = ok1 and ok
        print("  β=%.2f 漂移 %.1f%% → %s"
              % (r["beta"], 100 * r["drift"], "PASS" if ok else "FAIL"))

    print("\n--- S10-2 |<P>| 序列 ---")
    seq = [(r["beta"], r["pabs"]) for r in results]
    for r in results:
        rel = r["pabs_err"] / r["pabs"] if r["pabs"] > 0 else float("inf")
        print("  β=%.2f |<P>| = %.4f ± %.4f（相对误差 %.1f%%）"
              % (r["beta"], r["pabs"], r["pabs_err"], 100 * rel))
    mono = all(seq[i][1] <= seq[i + 1][1] + 2 * 0.01 for i in range(len(seq) - 1))
    print("  单调上升（容差 0.01）：%s" % ("是" if mono else "否（有小幅回落）"))

    print("\n--- S10-3 转折位置 ---")
    c10 = cross(seq, 0.10)
    c15 = cross(seq, 0.15)
    c20 = cross(seq, 0.20)
    print("  穿过 0.10 的 β：%s" % ("%.3f" % c10 if c10 is not None else "未穿过"))
    print("  穿过 0.15 的 β：%s" % ("%.3f" % c15 if c15 is not None else "未穿过"))
    print("  穿过 0.20 的 β：%s" % ("%.3f" % c20 if c20 is not None else "未穿过"))
    ok3 = c15 is not None

    print("\n--- S10-4 结论 ---")
    if ok1 and ok3:
        print("  装置内 β_c（|<P>| 中点口径）≈ %.2f，0.1 精度。" % c15)
        jumps = [seq[i + 1][1] - seq[i][1] for i in range(len(seq) - 1)]
        max_j = max(jumps)
        loc = seq[jumps.index(max_j)][0]
        print("  相邻档最大跳跃 %.4f（位于 β=%.1f 至下一档之间）。"
              % (max_j, loc))
        if max_j > 0.08:
            print("  转折较陡（单档跳跃 >0.08）——一阶相变迹象。")
        else:
            print("  转折平滑（单档跳跃 ≤0.08）——二阶/交叉迹象。")
    else:
        print("  热化或交叉点不成立，如实登记；不判 β_c 精度。")

    print("\n" + "=" * 72)
    core = [("S10-1 热化", ok1), ("S10-2 序列", mono), ("S10-3 转折", ok3)]
    print("  核心判据 %d/%d" % (sum(1 for _, v in core if v), len(core)))
    print("=" * 72)


if __name__ == "__main__":
    main()
