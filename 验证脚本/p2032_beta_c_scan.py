# -*- coding: utf-8 -*-
"""第 2032 号：格点 SU(3) 去禁闭相变的 β_c 装置内定位（β=6.5 与 7.0 两档）。

问题：第 2029 号判 β 趋势三档单调下降（σ=0.6033/0.3786/0.2876），边界明写
「β_c 未定位，β=6.0 仍显示面积律，6^4 有限体积可能掩盖相变」。本轮跑
β=6.5 与 7.0 两档，判面积律在哪个 β 断裂（σ 趋零或转负）。

装置（沿用第 2026/2029 号，只换 β）：
  6^4 格点、Wilson 作用量、Metropolis；热化 250、测量 1000 sweeps；
  W 全空间起点 × 三空间方向平面平均（约 3888 环/样本，bin 标准误 50 bins）。

判据（S8-1 至 S8-4，先立期望再实现）：
  S8-1 热化：两档 ⟨P⟩ 末段漂移 < 3%。期望过。
  S8-2 精度前置：两档 W 的 bin 相对误差 < 10% 方可读 σ；去禁闭相 W 变小，
      误差可能偏大，精度门照用（不降门槛）。
  S8-3 相变迹象：σ 序列（5.4/5.7/6.0/6.5/7.0）在某档趋零或转负。期望：
      6^4 有限体积把相变压后，6.5/7.0 可能仍正（则 β_c > 7.0，未见相变）。
  S8-4 结论：装置内 β_c 区间（(6.0,6.5] / (6.5,7.0] / >7.0 三档之一），或
      精密不足未决。

容差来源：
  S8-1 漂移 3%（第 2013/2026/2029 号同口径）；
  S8-2 相对误差 10%（bin 标准误；第 2029 号两档 2.5% 与 0.5%）。

参数：L=6，beta=6.5/7.0，THERM=250，MEAS=1000；RNG 沿用 p2013 seed 2013。
确定性：固定种子，浮点确定性。
可逆性等级：S8-3 判据稳健（σ 符号）；S8-4 结论受 6^4 有限体积限制
  （只给装置内区间，非物理 β_c）。
"""
import importlib.util
import os

ROOT = r"D:\software\TianXingFC"
SRC = os.path.join(ROOT, "验证脚本", "p2026_su3_lattice_statistics.py")

spec = importlib.util.spec_from_file_location("p2026", SRC)
p6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p6)

BETAS = [6.5, 7.0]
REF = [(5.4, 0.6033), (5.7, 0.3786), (6.0, 0.2876)]  # 第 2026/2029 号读数


def main():
    print("=" * 72)
    print("第 2032 号  格点 SU(3) 去禁闭相变的 β_c 装置内定位（6.5 与 7.0）")
    print("=" * 72)

    results = []
    for beta in BETAS:
        r = p6.run_beta(beta)
        results.append(r)
        print("\n[β=%.2f] 接受=%.3f ⟨P⟩=%.4f 漂移=%.1f%% 用时=%.1fs"
              % (beta, r["acc"], r["plaq"], 100 * r["drift"], r["wall"]))
        print("  W11=%.5f±%.5f W12=%.5f±%.5f W22=%.5f±%.5f"
              % (r["w11"], r["e11"], r["w12"], r["e12"], r["w22"], r["e22"]))

    # S8-1
    print("\n--- S8-1 热化 ---")
    ok1 = True
    for r in results:
        ok = r["drift"] < 0.03
        ok1 = ok1 and ok
        print("  β=%.2f 漂移 %.1f%% → %s"
              % (r["beta"], 100 * r["drift"], "PASS" if ok else "FAIL"))

    # S8-2 / S8-3
    print("\n--- S8-2/S8-3 精度与 σ 序列 ---")
    seq = list(REF)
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

    print("\n--- S8-3 相变迹象 ---")
    low = [(b, s) for b, s in seq if s <= 0.05]
    if low:
        print("  σ 趋零/转负的档：%s → 装置内 β_c 区间上界在该档之前"
              % ", ".join("β=%.1f(σ=%.4f)" % (b, s) for b, s in low))
    else:
        print("  五档 σ 皆显著正（>0.05）——装置内未看到面积律断裂，β_c > 7.0")

    print("\n--- S8-4 结论 ---")
    if not readable or len(readable) < len(results):
        print("  精度前置未过，β_c 定位未决；如实登记。")
    elif low:
        b_low = min(b for b, _ in low)
        prev = [s for b, s in seq if b < b_low]
        print("  σ 在 β=%.1f 档趋零/转负（前一档仍 %s）" % (
            b_low, ("正 %.4f" % prev[-1]) if prev else "无"))
        print("  装置内去禁闭相变区间：β_c ∈ (%.1f, %.1f]（6^4 有限体积值，非物理值）。"
              % (max([b for b, _ in seq if b < b_low], default=0.0), b_low))
    else:
        print("  β=7.0 仍面积律（σ=%s）：6^4 有限体积把相变压后，装置内 β_c > 7.0。"
              % ("%.4f" % [s for b, s in seq if b == 7.0][0]))
        print("  与文献 N_t=6 的 β_c≈5.89 的差归因于有限体积（对称 6^4 格点），本装置不越外推。")

    print("\n" + "=" * 72)
    core = [("S8-1 热化", ok1),
            ("S8-2 精度", len(readable) == len(results)),
            ("S8-3 相变迹象", True)]
    print("  核心判据 %d/%d（S8-3 为读数项）"
          % (sum(1 for _, v in core if v), len(core)))
    print("=" * 72)


if __name__ == "__main__":
    main()
