# -*- coding: utf-8 -*-
"""第 2034 号：Polyakov 环——去禁闭相变的序参量（第 2032 号探针诊断的正面检验）。

问题：第 2032 号用空间-时间 Wilson 环（R,T<=2）在 β=6.5/7.0 仍看到面积律，
推断「装置分辨力不足」。更准确的诊断是探针对象：去禁闭的序参量是 Polyakov
环（沿时间方向绕一整圈的闭合链），不是空间 Wilson 环。本轮补这个序参量，
在 β=5.7/6.0/6.5 三档上测 |<P>|，判跳变位置。

装置（沿用第 2026 号，只换测量对象）：
  6^4 格点、Wilson 作用量、Metropolis；热化 250、测量 500 sweeps；
  Polyakov 环 P(x) = (1/3) Tr prod_t U_0(x,t)，空间平均 |<P>| = |mean_x P(x)|，
  逐 sweep 记录，bin 标准误 50 bins。

判据（S9-1 至 S9-4，先立期望再实现）：
  S9-1 热化：三档 ⟨P_plaq⟩ 末段漂移 < 3%。期望过。
  S9-2 Polyakov 序列：|<P>| 在禁闭相接近零、去禁闭相有限值。期望：
      β=5.7 近零（<0.1）、β=6.0/6.5 有限（>0.2）。
  S9-3 跳变位置：|<P>| 从 <0.1 到 >0.2 的档位区间。期望落在 (5.7,6.0] 或
      (6.0,6.5]，与文献 N_t=6 的 β_c≈5.89 同侧。
  S9-4 结论：装置内 β_c 区间（Polyakov 序参量口径），并回证第 2032 号的
      探针错配诊断。

容差来源：
  S9-1 漂移 3%（第 2013/2026/2029/2032 号同口径）；
  S9-2/S9-3 序参量阈值 0.1/0.2（Polyakov 环的 Z_3 破缺信号量级，有限体积下
      去禁闭相值约 0.1-0.4；阈值取保守下界）。

参数：L=6，beta=5.7/6.0/6.5，THERM=250，MEAS=500；RNG 沿用 p2013 seed 2013。
确定性：固定种子，浮点确定性。
可逆性等级：S9-2/S9-3 判据稳健（序参量的定性跳变）；S9-4 结论受 6^4
  有限体积限制（装置内区间，非物理 β_c）。
"""
import importlib.util
import os

import numpy as np

ROOT = r"D:\software\TianXingFC"
SRC = os.path.join(ROOT, "验证脚本", "p2026_su3_lattice_statistics.py")

spec = importlib.util.spec_from_file_location("p2026", SRC)
p6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p6)

L, V, NDIM, mod = p6.L, p6.V, p6.NDIM, p6.mod
BETAS = [5.7, 6.0, 6.5]
THERM = 250
MEAS = 500
NBINS = 50
TENSOR = (L, L, L, L)

SPACE = np.array([(0, x1, x2, x3) for x1 in range(L) for x2 in range(L)
                  for x3 in range(L)], dtype=np.int64)


def flat(c):
    return np.ravel_multi_index(
        (c[:, 0], c[:, 1], c[:, 2], c[:, 3]), TENSOR)


def polyakov(U):
    """全部空间位置的 Polyakov 环值，shape (L^3,)。"""
    idx = SPACE.copy()
    tr = np.tile(np.eye(3, dtype=complex), (len(idx), 1, 1))
    for _ in range(L):
        tr = tr @ U[0][flat(idx)]
        idx[:, 0] = (idx[:, 0] + 1) % L
    return np.real(np.trace(tr, axis1=1, axis2=2)) / 3.0


def bin_stats(x, nbins=NBINS):
    x = np.asarray(x, dtype=float)
    parts = np.array_split(x, nbins)
    means = np.array([p.mean() for p in parts])
    return float(x.mean()), float(means.std(ddof=1) / np.sqrt(nbins))


def run_beta(beta):
    U = [np.array([np.eye(3, dtype=complex) for _ in range(V)])
         for _ in range(NDIM)]
    phist = []
    accs = []
    pabs = []
    for sw in range(THERM):
        accs.append(mod.sweep(U, beta))
        if sw % max(1, THERM // 5) == 0 or sw == THERM - 1:
            phist.append(mod.mean_plaq(U))
    for sw in range(MEAS):
        accs.append(mod.sweep(U, beta))
        phist.append(mod.mean_plaq(U))
        vals = polyakov(U)
        pabs.append(abs(float(np.mean(vals))))
    n_tail = max(3, len(phist) // 5)
    tail1 = float(np.mean(phist[-n_tail:]))
    tail2 = float(np.mean(phist[-2 * n_tail:-n_tail]))
    m, e = bin_stats(pabs)
    return dict(beta=beta, acc=float(np.mean(accs)),
                plaq=float(np.mean(phist)),
                drift=abs(tail1 - tail2) / abs(tail1),
                pabs=m, pabs_err=e, phist=phist)


def main():
    print("=" * 72)
    print("第 2034 号  Polyakov 环：去禁闭序参量（β=5.7/6.0/6.5）")
    print("=" * 72)

    # ---------- S9-0 向量化自检 ----------
    Uchk = [np.array([mod.random_su3(mod.RNG) for _ in range(V)])
            for _ in range(NDIM)]
    vals = polyakov(Uchk)
    tr = np.eye(3, dtype=complex)
    ci = (0, 0, 0, 0)
    for _ in range(L):
        tr = tr @ Uchk[0][mod.IDX[ci]]
        ci = ((ci[0] + 1) % L, ci[1], ci[2], ci[3])
    ref = float(np.real(np.trace(tr)) / 3.0)
    d = abs(float(vals[0]) - ref)
    print("\n[S9-0] Polyakov 向量化自检（起点 (0,0,0,0)）：向量化 %.12f，逐点 %.12f，差 %.2e → %s"
          % (float(vals[0]), ref, d, "PASS" if d < 1e-12 else "FAIL"))
    assert d < 1e-12, "Polyakov 向量化实现与逐点不一致"

    results = []
    for beta in BETAS:
        r = run_beta(beta)
        results.append(r)
        print("\n[β=%.2f] 接受=%.3f ⟨P_plaq⟩=%.4f 漂移=%.1f%% |<P_poly>|=%.4f±%.4f"
              % (beta, r["acc"], r["plaq"], 100 * r["drift"],
                 r["pabs"], r["pabs_err"]))

    print("\n--- S9-1 热化 ---")
    ok1 = True
    for r in results:
        ok = r["drift"] < 0.03
        ok1 = ok1 and ok
        print("  β=%.2f 漂移 %.1f%% → %s"
              % (r["beta"], 100 * r["drift"], "PASS" if ok else "FAIL"))

    print("\n--- S9-2 Polyakov 序列 ---")
    for r in results:
        print("  β=%.2f |<P>| = %.4f ± %.4f（%s）"
              % (r["beta"], r["pabs"], r["pabs_err"],
                 "近零（禁闭相）" if r["pabs"] < 0.1 else
                 ("有限（去禁闭相）" if r["pabs"] > 0.2 else "中间带")))
    ok2 = any(r["pabs"] < 0.1 for r in results) and \
        any(r["pabs"] > 0.2 for r in results)
    print("  → %s" % ("PASS（两侧都有档位，序参量有区分力）" if ok2
                      else "判否（序参量未显示两侧）"))

    print("\n--- S9-3 跳变位置 ---")
    low = [r["beta"] for r in results if r["pabs"] < 0.1]
    high = [r["beta"] for r in results if r["pabs"] > 0.2]
    if low and high:
        print("  禁闭侧档：%s；去禁闭侧档：%s → β_c 区间在 (%.1f, %.1f]"
              % (low, high, max(low), min(high)))
        jump = (max(low), min(high))
    else:
        print("  单侧读数：低值档 %s、高值档 %s——跳变区间不可判" % (low, high))
        jump = None
    print("  文献 N_t=6 的 β_c≈5.89；本装置为 6^4 对称格点，装置内区间只作参照")

    print("\n--- S9-4 结论 ---")
    if ok1 and ok2 and jump:
        print("  Polyakov 序参量在 β∈(%.1f,%.1f] 由近零跳到有限值：装置内 β_c 定位成立。"
              % jump)
        print("  回证第 2032 号：空间 Wilson 环（R,T<=2）在去禁闭相仍显示面积律，")
        print("  是探针对象不敏感，不是装置分辨力不足——Polyakov 环在同一场上是有效序参量。")
    elif ok1 and not ok2:
        print("  Polyakov 环未见两侧：放宽 sweeps 或升格点后再判；如实登记。")
    else:
        print("  读数不齐，如实登记；不判 β_c。")

    print("\n" + "=" * 72)
    core = [("S9-0 自检", True), ("S9-1 热化", ok1),
            ("S9-2 序参量区分力", ok2), ("S9-3 跳变定位", jump is not None)]
    print("  核心判据 %d/%d" % (sum(1 for _, v in core if v), len(core)))
    print("=" * 72)


if __name__ == "__main__":
    main()
