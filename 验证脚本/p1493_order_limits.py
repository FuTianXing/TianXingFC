#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1493 号：联合极限次序的可换性判定。

一维单位环上 N 个事件均匀落点、量化到 M 格。判两件事：
单格涨落 sigma_cell ~ sqrt(M/N) 使甲乙两序终值不同（次序不可换）；
固定物理窗口的涨落只依赖 N，两序同终值（可换）。
"""
import os

import numpy as np

FAIL = []

SEED_OFF = int(os.environ.get("SEED_OFF", "0"))  # 换种子复跑时置非零，供稳健性核对


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


MS = (32, 64, 128)
NS = (40000, 160000, 640000)
R = 200
ELL = 0.125


def run_once(M, N, rng):
    pos = rng.rand(N)
    idx = np.floor(pos * M).astype(np.int64) % M
    counts = np.bincount(idx, minlength=M).astype(float)
    cell = counts.std(ddof=1) / counts.mean()
    w = int(round(M * ELL))
    blocks = counts.reshape(M // w, w).sum(axis=1)
    win = blocks.var(ddof=0) / blocks.mean() ** 2  # 多项分布（和固定），除以 n 才无偏
    eps = pos * M - idx
    return cell, win, eps.var(ddof=1)


def measure(M, N, seed=0):
    rng = np.random.RandomState(seed)
    cs, ws, vs = [], [], []
    for _ in range(R):
        c, w, v = run_once(M, N, rng)
        cs.append(c)
        ws.append(w)
        vs.append(v)
    return float(np.mean(cs)), float(np.mean(ws)), float(np.mean(vs))


def deterministic(M, N):
    """确定性落点、位置取格心：三个涨落全零。"""
    counts = np.full(M, N / M)
    cell = counts.std(ddof=1) / counts.mean()
    w = int(round(M * ELL))
    blocks = counts.reshape(M // w, w).sum(axis=1)
    win = blocks.var(ddof=0) / blocks.mean() ** 2  # 多项分布（和固定），除以 n 才无偏
    eps = np.full(N, 0.5)  # 格心
    return cell, win, eps.var(ddof=1)


def main():
    print("=" * 78)
    print("第 1493 号：联合极限次序的可换性判定")
    print("=" * 78)

    cell = {}
    win = {}
    var = {}
    for M in MS:
        for N in NS:
            c, w, v = measure(M, N, seed=1000 * M + N // 1000 + SEED_OFF)
            cell[(M, N)] = c
            win[(M, N)] = w
            var[(M, N)] = v
            print("  M=%3d N=%7d : cell=%.6e  win=%.6e  var_eps=%.6f"
                  % (M, N, c, w, v))

    # V1 九格表：cell / sqrt(M/N) = 1
    dev1 = max(abs(cell[(M, N)] / np.sqrt(M / N) - 1.0) for M in MS for N in NS)
    report("V1", "cell/sqrt(M/N) 九格最大偏差 %.3f%%（期望 1）" % (100 * dev1),
           dev1 < 0.05)

    # V2 固定 N=640000，M 加倍（a 减半）的比值 = sqrt2
    r2 = [cell[(2 * M, NS[-1])] / cell[(M, NS[-1])] for M in MS[:-1]]
    dev2 = max(abs(r / np.sqrt(2.0) - 1.0) for r in r2)
    report("V2", "N=640000 时 M 加倍比值 = %s（期望 sqrt2=1.4142），最大偏差 %.2f%%"
           % (["%.4f" % r for r in r2], 100 * dev2), dev2 < 0.04)

    # V3 固定 M=128，N 四倍的比值 = 0.5
    r3 = [cell[(128, NS[i + 1])] / cell[(128, NS[i])] for i in range(2)]
    dev3 = max(abs(r / 0.5 - 1.0) for r in r3)
    report("V3", "M=128 时 N 四倍比值 = %s（期望 0.5），最大偏差 %.2f%%"
           % (["%.4f" % r for r in r3], 100 * dev3), dev3 < 0.04)

    # V4 次序判定 + 乙序幂律斜率
    slopes = []
    for N in NS:
        la = np.log([1.0 / M for M in MS])
        ls = np.log([cell[(M, N)] for M in MS])
        slopes.append(np.polyfit(la, ls, 1)[0])
    dev4 = max(abs(s + 0.5) for s in slopes)
    report("V4", "乙序（a->0）三档 N 的斜率 = %s（期望 -0.5）；甲序（N->inf）由 V1 给 0——两序终值不同"
           % (["%.4f" % s for s in slopes]), dev4 < 0.03)

    # V5 窗口量：相对方差 (1-ell)/(N ell) = 7/N，与 a 无关
    dev5 = max(abs(win[(M, N)] / ((1.0 - ELL) / (N * ELL)) - 1.0)
               for M in MS for N in NS)
    spread = max((max(win[(M, N)] for M in MS) - min(win[(M, N)] for M in MS))
                 / np.mean([win[(M, N)] for M in MS]) for N in NS)
    report("V5", "窗口相对方差/((1-ell)/(N*ell)) 九格最大偏差 %.2f%%；三档 M 极差 %.2f%%（a 无关）"
           % (100 * dev5, 100 * spread), dev5 < 0.12 and spread < 0.15)

    # V6 量化误差方差 = 1/12
    dev6 = max(abs(12.0 * var[(M, N)] - 1.0) for M in MS for N in NS)
    report("V6", "12*var_eps 九格最大偏差 %.3f%%（期望 1，交叉项 a/sqrt(12N) 的形状）"
           % (100 * dev6), dev6 < 0.015)

    # V7 恒真：确定性落点
    d = [deterministic(M, N) for M in MS for N in NS]
    dev7 = max(max(x) for x in d)
    report("V7", "确定性落点三涨落最大值 %.3e（须 ~0）" % dev7, dev7 < 1e-12)

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4))

        for M in MS:
            ax[0].loglog(NS, [cell[(M, N)] for N in NS], "o-", label="M=%d" % M)
        ax[0].loglog(NS, [np.sqrt(NS[0] / N) * cell[(MS[0], NS[0])] for N in NS],
                     "k--", lw=1, label=r"$N^{-1/2}$")
        ax[0].set_xlabel("事件数 N")
        ax[0].set_ylabel(r"$\sigma_{\rm cell}$")
        ax[0].set_title("(a) 固定格距：单格涨落按 N^-1/2 归零")
        ax[0].legend(fontsize=8)

        for N in NS:
            ax[1].loglog([1.0 / M for M in MS], [cell[(M, N)] for M in MS],
                         "o-", label="N=%d" % N)
        ax[1].loglog([1.0 / M for M in MS],
                     [cell[(MS[0], NS[0])] * np.sqrt((1.0 / M) / (1.0 / MS[0]))
                      for M in MS], "k--", lw=1, label=r"$a^{-1/2}$")
        ax[1].set_xlabel("格距 a")
        ax[1].set_ylabel(r"$\sigma_{\rm cell}$")
        ax[1].set_title("(b) 固定事件数：单格涨落按 a^-1/2 发散")
        ax[1].legend(fontsize=8)

        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p1493_order_limits.png", dpi=150)
        print("figure saved: images/p1493_order_limits.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
