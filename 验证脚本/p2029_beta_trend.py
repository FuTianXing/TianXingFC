# -*- coding: utf-8 -*-
"""第 2029 号：格点 SU(3) 面积律的 β 趋势（β=5.4 与 6.0 两档，第 2026 号余项）。

问题：第 2013 号的 S3-3 要求 σ(β) 为正且随 β 增大而下降（弱耦合方向 σ 应变小），
此前从未判过——第 2013 号统计不足、第 2026 号只做 β=5.7 一档。本轮补
β=5.4 与 β=6.0 两档，与第 2026 号的 β=5.7（σ=0.3786）合成三档序列。

装置（沿用第 2026 号的测量，只换 β）：
  6^4 格点、Wilson 作用量、Metropolis；热化 250、测量 1000 sweeps；
  W 全空间起点 × 三空间方向平面平均（约 3888 环/样本，bin 标准误 50 bins）。

判据（S7-1 至 S7-4，先立期望再实现）：
  S7-1 热化：两档 ⟨P⟩ 末段漂移 < 3%。期望过。
  S7-2 精度：两档 W 的 bin 相对误差 < 10%。期望过（第 2026 号 0.9%）。
  S7-3 β 趋势：σ(5.4) > σ(5.7) > σ(6.0) 单调下降。期望通过（禁闭相）。
      注意 β=6.0 已接近 SU(3) 去禁闭相变，σ 可能趋零或变负——两种读出都
      有信息：单调下降 = 禁闭相正确趋势；σ(6.0) 趋零/判否 = 去禁闭相边界。
  S7-4 结论：面积律在 β∈[5.4,6.0] 全区间成立（单调）或 β 上界在 6.0 附近。

容差来源：
  S7-1 漂移 3%（第 2013/2026 号同口径）；
  S7-2 相对误差 10%（bin 标准误；第 2026 号已达 0.9%）。

参数：L=6，beta=5.4/6.0，THERM=250，MEAS=1000；RNG 沿用 p2013 seed 2013。
确定性：固定种子，浮点确定性。
可逆性等级：S7-3 判据稳健（三档 σ 符号与单调性）；S7-4 结论受 β=6.0 相变
  位置不确定性的限制（未做 β_c 定位，只判趋势与面积律有无）。
"""
import importlib.util
import os

ROOT = r"D:\software\TianXingFC"
SRC = os.path.join(ROOT, "验证脚本", "p2026_su3_lattice_statistics.py")

spec = importlib.util.spec_from_file_location("p2026", SRC)
p6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p6)

BETAS = [5.4, 6.0]
REF = dict(beta=5.7, sigma=0.3786)  # 第 2026 号读数（对照）


def main():
    print("=" * 72)
    print("第 2029 号  格点 SU(3) 面积律的 β 趋势（β=5.4 与 6.0，第 2026 号余项）")
    print("=" * 72)

    results = []
    for beta in BETAS:
        r = p6.run_beta(beta)
        results.append(r)
        print("\n[β=%.2f] 接受=%.3f ⟨P⟩=%.4f 漂移=%.1f%% 用时=%.1fs"
              % (beta, r["acc"], r["plaq"], 100 * r["drift"], r["wall"]))
        print("  W11=%.5f±%.5f W12=%.5f±%.5f W22=%.5f±%.5f"
              % (r["w11"], r["e11"], r["w12"], r["e12"], r["w22"], r["e22"]))

    # S7-1 热化
    print("\n--- S7-1 热化 ---")
    ok1 = True
    for r in results:
        ok = r["drift"] < 0.03
        ok1 = ok1 and ok
        print("  β=%.2f 漂移 %.1f%% → %s"
              % (r["beta"], 100 * r["drift"], "PASS" if ok else "FAIL"))

    # S7-2 / S7-3
    print("\n--- S7-2/S7-3 面积律与 σ 序列 ---")
    seq = [(REF["beta"], REF["sigma"])]
    readable = []
    for r in results:
        ws = [r["w11"], r["w12"], r["w22"]]
        es = [r["e11"], r["e12"], r["e22"]]
        rel = max(e / abs(w) for e, w in zip(es, ws)
                  if abs(w) > 1e-12) if min(ws) > 0 else float("inf")
        print("  β=%.2f W 相对误差 %.1f%%" % (r["beta"], 100 * rel))
        if rel < 0.10:
            sigma, mu, resid, resid2 = p6.mod.fit_sigma(*ws)
            print("     σ=%.4f μ=%.4f 面积残差=%.2e 周长残差=%.2e → %s"
                  % (sigma, mu, resid, resid2,
                     "面积优" if resid < resid2 else "周长优"))
            seq.append((r["beta"], sigma))
            readable.append((r["beta"], sigma, resid < resid2))
        else:
            print("     统计不足，σ 不读")

    seq.sort()
    print("\n  σ 序列（β, σ）：" + " ".join(
        "(%.1f,%.4f)" % (b, s) for b, s in seq))

    print("\n--- S7-3 趋势 ---")
    mono = None
    if len(seq) >= 2:
        mono = all(seq[i][1] > seq[i + 1][1] for i in range(len(seq) - 1))
        print("  σ 随 β 单调下降：%s"
              % ("是（禁闭相正确趋势）" if mono else "否"))
    else:
        print("  可读档位不足两档")

    print("\n--- S7-4 结论 ---")
    if len(seq) == 3:
        allpos = all(s > 0 for _, s in seq)
        if mono and allpos:
            print("  三档 σ 皆正且随 β 下降：面积律在 β∈[5.4,6.0] 全区间成立，")
            print("  禁闭相与 3+1 维相容（装置内）；第 2013 号 S3-3 判是。")
        elif seq[-1][1] <= 0.05:
            print("  β=6.0 的 σ 趋零或转负：禁闭相在 β≈6.0 附近终止（去禁闭相边界），")
            print("  面积律的 β 上界在这一档；禁闭相与 3+1 维相容但限 β<6。")
        else:
            print("  σ 非单调：读数如实登记，趋势判否；须核对 6.0 档是否已在去禁闭相。")
    else:
        print("  可读档位不足三档，如实登记。")

    print("\n" + "=" * 72)
    core = [("S7-1 热化", ok1),
            ("S7-2 精度", len(readable) == len(results)),
            ("S7-3 趋势", bool(mono) if len(seq) >= 2 else False)]
    for name, v in core:
        print("  %-12s %s" % (name, "PASS" if v else "判否/未决"))
    print("  核心判据 %d/%d" % (sum(1 for _, v in core if v), len(core)))
    print("=" * 72)


if __name__ == "__main__":
    main()
