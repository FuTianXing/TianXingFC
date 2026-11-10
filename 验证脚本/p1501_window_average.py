#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1501 号：窗口平均涨落的精确式与 w 依赖。

w 个窗口（各占 ell）的合计服从 Binomial(N, w*ell)，
相对方差 = (1-w*ell)/(N*w*ell)；w=1/ell（覆盖全环）时归零。
"""
import os

import numpy as np

FAIL = []
SEED_OFF = int(os.environ.get("SEED_OFF", "0"))

M = 128
ELL = 0.125
WS = int(round(M * ELL))  # 每窗口格数 = 16
WS_LIST = (1, 2, 4, 8)
NS = (40000, 160000, 640000)
R = 8000
P_UNIFORM = np.full(M, 1.0 / M)


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def relvar(N, w, seed):
    rng = np.random.RandomState(seed)
    vals = np.empty(R)
    k = w * WS
    for i in range(R):
        c = rng.multinomial(N, P_UNIFORM)
        vals[i] = c[:k].sum()
    return float(vals.var(ddof=1) / vals.mean() ** 2)


def theory(N, w):
    return (1.0 - w * ELL) / (N * w * ELL)


def main():
    print("=" * 78)
    print("第 1501 号：窗口平均涨落的精确式与 w 依赖")
    print("=" * 78)

    rv = {}
    for w in WS_LIST:
        for N in NS:
            rv[(w, N)] = relvar(N, w, seed=1000 * w + N // 100 + SEED_OFF)
            print("  w=%d N=%7d : 相对方差=%.6e  解析=%.6e"
                  % (w, N, rv[(w, N)], theory(N, w)))

    for tag, w in (("V1", 1), ("V2", 2), ("V3", 4)):
        dev = max(abs(rv[(w, N)] / theory(N, w) - 1.0) for N in NS)
        report(tag, "w=%d 三档 N 对 (1-w*ell)/(N*w*ell) 最大偏差 %.2f%%"
               % (w, 100 * dev), dev < 0.05)

    # V4 恒真：覆盖全环，总和恒为 N
    v4 = [rv[(8, N)] for N in NS]
    report("V4", "w=8（覆盖全环）三档相对方差 = %s（须 ~0）"
           % (["%.2e" % v for v in v4],), max(v4) < 1e-12)

    # V5 线性：y = relvar*N*ell*w = 1 - w*ell
    xs, ys = [], []
    for w in (1, 2, 4):
        ys.append(np.mean([rv[(w, N)] * N * ELL * w for N in NS]))
        xs.append(w * ELL)
    p = np.polyfit(xs, ys, 1)
    report("V5", "y=relvar*N*ell*w 对 x=w*ell：斜率 %.4f（期望 -1）、截距 %.4f（期望 1）"
           % (p[0], p[1]), abs(p[0] + 1.0) < 0.06 and abs(p[1] - 1.0) < 0.05)

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4))

        for w in (1, 2, 4):
            ax[0].loglog(NS, [rv[(w, N)] for N in NS], "o-", label="w=%d" % w)
            ax[0].loglog(NS, [theory(N, w) for N in NS], "k--", lw=0.8)
        ax[0].set_xlabel("事件数 N")
        ax[0].set_ylabel("窗口合计的相对方差")
        ax[0].set_title("(a) 三档窗口数的相对方差对解析线")
        ax[0].legend(fontsize=8)

        ww = np.array([1, 2, 4, 8])
        ax[1].plot(ww * ELL, [1 - w * ELL for w in ww], "k--", label="1-w*ell")
        for N in NS:
            ys2 = [rv[(w, N)] * N * ELL * w for w in (1, 2, 4)]
            ax[1].plot(np.array([1, 2, 4]) * ELL, ys2, "o", label="N=%d" % N)
        ax[1].set_xlabel(r"$w\ell$")
        ax[1].set_ylabel(r"相对方差$\times N\ell w$")
        ax[1].set_title("(b) 线性关系：1 减 w*ell")
        ax[1].legend(fontsize=8)
        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p1501_window_average.png", dpi=150)
        print("figure saved: images/p1501_window_average.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
