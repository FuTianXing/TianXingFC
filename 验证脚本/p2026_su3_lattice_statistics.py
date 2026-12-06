# -*- coding: utf-8 -*-
"""第 2026 号：格点 SU(3) 面积律的统计升级（第 2013 号未决项的重跑）。

问题：第 2013 号判「装置可用、面积律未决」——Wilson 环 W(1,1)/W(1,2)/W(2,2)
的相对误差约 96%，σ 不可读。诊断：第 2013 号的测量只在单点（起点 i=0、
单一空间-时间平面）取 Wilson 环，方差极大。本轮不改格点规模（保持 6^4，
隔离「统计」这一个变量），把测量改为全空间起点 × 三个空间方向平面的
向量化平均（约 3×6^4 ≈ 3888 个环/样本），并加长采样。

装置（沿用第 2013 号，只改测量与采样长度）：
  6^4 周期格点、SU(3) Wilson 作用量、Metropolis（small_su3 eps=0.25）、
  冷启动 U=I、beta=5.7、热化 250 sweeps、测量 1000 sweeps（每 sweep 测 W）。
  W(R,T) 测量：对每个空间方向 mu in {1,2,3}，取全部 V=6^4 个起点，
  沿 mu 走 R 步、沿时间 0 走 T 步、原路返回，批量矩阵乘后对 trace 取平均；
  三平面合并平均。向量化实现，成本毫秒级。

向量化实现的自检（S6-0）：
  随机 SU(3) 场上，本脚本 wilson_plane(U, 1, R, T) 的第 0 个分量
  （起点 (0,0,0,0)）与第 2013 号 mod.wilson(U, R, T) 逐位相等（差 < 1e-12）。

判据（S6-1 至 S6-4，先立期望再实现）：
  S6-1 热化：⟨P⟩ 末段相对漂移 < 3%。期望过（第 2013 号同装置已过）。
  S6-2 面积律（精度前置）：三档 W 的 bin 标准误相对误差 < 10% 方可读 σ；
      读得后拟合 ln W = -σ·RT - μ·2(R+T)，要求 σ > 0 且面积项残差 < 周长
      项残差。期望：误差降到 10% 以下（空间平均把方差压两个量级）。
  S6-3 β 趋势：本轮单档 β=5.7，趋势不判；登记为下一轮补两档。
  S6-4 结论：面积律判是 / 判否 / 仍未决（三档之一）。

容差来源（误差预算）：
  S6-1 漂移 3%（第 2013 号同口径）；
  S6-2 相对误差 10%（bin 标准误，50 bins；第 2013 号 96% 的目标降一个量级）；
  W 均值与误差用分 bin 统计（bin 均值散布 / sqrt(bins)），不作朴素 std/sqrt(N)
  ——采样逐 sweep 自相关，朴素标准误会低估。

参数：L=6，V=216 站点×4 链，边 6^4×4=5184 个 SU(3) 矩阵；beta=5.7；
  THERM=250，MEAS=1000；RNG 沿用 p2013 的 seed 2013。
确定性：固定种子，浮点确定性。
可逆性等级：S6-2 判据稳健（bin 统计是标准做法）；测量向量化经 S6-0 自检。
"""
import importlib.util
import os
import time

import numpy as np

ROOT = r"D:\software\TianXingFC"
SRC = os.path.join(ROOT, "验证脚本", "p2013_su3_lattice_confinement.py")

spec = importlib.util.spec_from_file_location("p2013", SRC)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

L, V, NDIM = mod.L, mod.V, mod.NDIM
BETAS = [5.7]
THERM = 250
MEAS = 1000
NBINS = 50

STARTS = np.array(mod.COORDS, dtype=np.int64)  # (V, 4)
TENSOR = (L, L, L, L)


def flat(c):
    return np.ravel_multi_index(
        (c[:, 0], c[:, 1], c[:, 2], c[:, 3]), TENSOR)


def wilson_plane(U, mu, R, T):
    """单平面（mu 空间方向、0 时间方向）全部起点的 Wilson 环值，shape (V,)。"""
    idx = STARTS.copy()
    n = idx.shape[0]
    tr = np.tile(np.eye(3, dtype=complex), (n, 1, 1))
    for _ in range(R):
        tr = tr @ U[mu][flat(idx)]
        idx[:, mu] = (idx[:, mu] + 1) % L
    for _ in range(T):
        tr = tr @ U[0][flat(idx)]
        idx[:, 0] = (idx[:, 0] + 1) % L
    for _ in range(R):
        idx[:, mu] = (idx[:, mu] - 1) % L
        tr = tr @ np.conj(np.transpose(U[mu][flat(idx)], (0, 2, 1)))
    for _ in range(T):
        idx[:, 0] = (idx[:, 0] - 1) % L
        tr = tr @ np.conj(np.transpose(U[0][flat(idx)], (0, 2, 1)))
    return np.real(np.trace(tr, axis1=1, axis2=2)) / 3.0


def wilson_all(U, R, T):
    """三空间方向平面、全部起点的平均（单样本）。"""
    return float(np.mean(np.concatenate(
        [wilson_plane(U, mu, R, T) for mu in (1, 2, 3)])))


def bin_stats(x, nbins=NBINS):
    """分 bin 均值与标准误（自相关修正的标准做法）。"""
    x = np.asarray(x, dtype=float)
    parts = np.array_split(x, nbins)
    means = np.array([p.mean() for p in parts])
    return float(x.mean()), float(means.std(ddof=1) / np.sqrt(nbins))


def run_beta(beta):
    U = [np.array([np.eye(3, dtype=complex) for _ in range(V)])
         for _ in range(NDIM)]
    phist = []
    accs = []
    w11, w12, w22 = [], [], []
    t0 = time.time()
    for sw in range(THERM):
        accs.append(mod.sweep(U, beta))
        if sw % max(1, THERM // 5) == 0 or sw == THERM - 1:
            phist.append(mod.mean_plaq(U))
    for sw in range(MEAS):
        accs.append(mod.sweep(U, beta))
        phist.append(mod.mean_plaq(U))
        w11.append(wilson_all(U, 1, 1))
        w12.append(wilson_all(U, 1, 2))
        w22.append(wilson_all(U, 2, 2))
    n_tail = max(3, len(phist) // 5)
    tail1 = float(np.mean(phist[-n_tail:]))
    tail2 = float(np.mean(phist[-2 * n_tail:-n_tail]))
    m11, e11 = bin_stats(w11)
    m12, e12 = bin_stats(w12)
    m22, e22 = bin_stats(w22)
    return dict(beta=beta, acc=float(np.mean(accs)),
                plaq=float(np.mean(phist)),
                drift=abs(tail1 - tail2) / abs(tail1),
                phist=phist,
                w11=m11, w12=m12, w22=m22,
                e11=e11, e12=e12, e22=e22,
                wall=time.time() - t0)


def main():
    print("=" * 72)
    print("第 2026 号  格点 SU(3) 面积律的统计升级（第 2013 号未决项重跑）")
    print("=" * 72)

    # ---------- S6-0 向量化自检 ----------
    Uchk = [np.array([mod.random_su3(mod.RNG) for _ in range(V)])
            for _ in range(NDIM)]
    print("\n[S6-0] 向量化 Wilson 环自检（随机场，起点 (0,0,0,0)，mu=1）：")
    ok0 = True
    for (R, T) in [(1, 1), (1, 2), (2, 2)]:
        mine = float(wilson_plane(Uchk, 1, R, T)[0])
        ref = float(mod.wilson(Uchk, R, T))
        d = abs(mine - ref)
        ok0 = ok0 and d < 1e-12
        print("  W(%d,%d)：向量化 %.12f，逐点 %.12f，差 %.2e"
              % (R, T, mine, ref, d))
    print("  → %s" % ("PASS（向量化实现正确）" if ok0 else "FAIL"))
    assert ok0, "向量化实现与逐点实现不一致"

    # ---------- 采样 ----------
    results = []
    for beta in BETAS:
        r = run_beta(beta)
        results.append(r)
        print("\n[β=%.2f] 接受=%.3f ⟨P⟩=%.4f 漂移=%.1f%% 用时=%.1fs"
              % (beta, r["acc"], r["plaq"], 100 * r["drift"], r["wall"]))
        print("  ⟨P⟩轨迹（首末各五）：%s ... %s"
              % (" ".join("%.3f" % v for v in r["phist"][:5]),
                 " ".join("%.3f" % v for v in r["phist"][-5:])))
        print("  W11=%.5f±%.5f W12=%.5f±%.5f W22=%.5f±%.5f（bin 标准误，%d bins）"
              % (r["w11"], r["e11"], r["w12"], r["e12"], r["w22"], r["e22"], NBINS))

    # ---------- S6-1 热化 ----------
    print("\n--- S6-1 热化 ---")
    ok1 = True
    for r in results:
        ok = r["drift"] < 0.03
        ok1 = ok1 and ok
        print("  β=%.2f 漂移 %.1f%% → %s"
              % (r["beta"], 100 * r["drift"], "PASS" if ok else "FAIL"))

    # ---------- S6-2 面积律（精度前置） ----------
    print("\n--- S6-2 面积律（精度前置：bin 标准误 < 10%） ---")
    readable = []
    for r in results:
        ws = [r["w11"], r["w12"], r["w22"]]
        es = [r["e11"], r["e12"], r["e22"]]
        rel = max(e / abs(w) for e, w in zip(es, ws) if abs(w) > 1e-12) \
            if min(ws) > 0 else float("inf")
        print("  β=%.2f W 相对误差 %.1f%%（%s）"
              % (r["beta"], 100 * rel,
                 "可读" if rel < 0.10 else "统计仍不足"))
        if rel < 0.10:
            sigma, mu, resid, resid2 = mod.fit_sigma(*ws)
            print("     σ=%.4f μ=%.4f 面积残差=%.2e 周长残差=%.2e → %s"
                  % (sigma, mu, resid, resid2,
                     "面积优" if resid < resid2 else "周长优"))
            readable.append((r["beta"], sigma, mu, resid, resid2, rel))

    # ---------- S6-3 β 趋势 ----------
    print("\n--- S6-3 β 趋势 ---")
    print("  本轮单档 β=5.7（%s）；两档趋势（σ 随 β 下降）登记为下一轮补。"
          % ("面积律可读" if readable else "精度前置未过"))

    # ---------- S6-4 结论 ----------
    print("\n--- S6-4 结论 ---")
    if readable:
        beta, sigma, mu, resid, resid2, rel = readable[0]
        pos = sigma > 0
        area_better = resid < resid2
        print("  β=%.2f：σ=%.4f（%s），面积项残差 %.2e 对周长项 %.2e（%s）。"
              % (beta, sigma, "正" if pos else "负", resid, resid2,
                 "面积优" if area_better else "周长优"))
        if pos and area_better:
            print("  结论：面积律成立——W 随 RT 指数衰减，%s 判「格点 SU(3) 在 3+1 维的禁闭相存在」。" % "本轮")
            print("  σ 绝对值仍无物理意义（格点单位、无连续极限外推）；面积律的定性结论与第 2013 号装置一致。")
        else:
            print("  结论：面积律判否或周长项更优——%s" % (
                "σ 为负（无禁闭）" if not pos else "面积项不优于周长项"))
    else:
        print("  统计升级未达 10% 精度门槛，面积律仍未决；如实登记，不读 σ 符号。")

    print("\n" + "=" * 72)
    core = [("S6-0 自检", ok0), ("S6-1 热化", ok1),
            ("S6-2 面积律", bool(readable))]
    n_pass = sum(1 for _, v in core if v)
    for name, v in core:
        print("  %-12s %s" % (name, "PASS" if v else "判否/未决"))
    print("  核心判据 %d/%d" % (n_pass, len(core)))
    print("=" * 72)


if __name__ == "__main__":
    main()
