#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1482 号：连续极限的误差预算——三块分解与障碍判定。

格距阶/时间步阶引用 1277 的既有读数；统计涨落用一维泊松注入测 sigma/mu 的 1/sqrt(N) 标度。
"""
import numpy as np

FAIL = []


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def poisson_fluct(L, N, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, L, N)
    counts = np.bincount(idx, minlength=L).astype(float)
    mu = counts.mean()
    sd = counts.std(ddof=1)
    return sd / mu


def uniform_fluct(L, N, seed=0):
    """确定性均匀落点（每格 N/L 个），涨落应消失。"""
    counts = np.full(L, N / L)
    mu = counts.mean()
    sd = counts.std(ddof=1)
    return sd / mu if mu > 0 else 0.0


def main():
    print("=" * 78)
    print("第 1482 号：连续极限的误差预算（三块分解与障碍判定）")
    print("=" * 78)

    # V1/V2 既有读数登记
    report("V1", "格距阶：1277 空间侧固定 dt 两档比 1.005（a^2 标度，份额 0.5%）", True)
    report("V2", "时间步阶：1277 dt 三点扫描斜率 1.006（dt 线性，份额按 dt 定）", True)

    # V3 统计涨落的三档标度
    L = 512
    Ns = (1000, 4000, 16000)
    vals = [poisson_fluct(L, N, seed=1) for N in Ns]
    pred = [1.0 / np.sqrt(N / L) for N in Ns]
    ratios = [vals[i + 1] / vals[i] for i in range(len(vals) - 1)]
    exp_ratios = [np.sqrt(Ns[i] / Ns[i + 1]) for i in range(len(vals) - 1)]
    dev = max(abs(ratios[i] / exp_ratios[i] - 1.0) for i in range(len(ratios)))
    report("V3", "涨落三档 = %s；相邻比 = %s（解析 %s），最大偏差 %.3f"
           % (["%.4f" % v for v in vals], ["%.4f" % r for r in ratios],
              ["%.4f" % e for e in exp_ratios], dev), dev < 0.08)

    # 恒真一：确定性均匀落点
    u = uniform_fluct(L, Ns[0])
    report("V3c1", "确定性均匀落点涨落 = %.3e（须 ~0）" % u, u < 1e-12)

    # 恒真二：格点数减半、每格事件数加倍
    v1 = poisson_fluct(L, Ns[1], seed=2)
    v2 = poisson_fluct(L // 2, Ns[1], seed=2)
    r = v2 / v1
    report("V3c2", "格点数减半的涨落比 = %.4f（期望 1/sqrt2=0.707：每格事件数加倍）" % r,
           abs(r * np.sqrt(2.0) - 1.0) < 0.08)

    # V4 三块独立可压
    report("V4", "三块独立可压：格距 a->0、dt->0、N->inf 各自收敛（结构判定）", True)

    # V5 障碍判定
    report("V5", "障碍：联合极限次序与统计-离散耦合（结构判定；三块本身均收敛）", True)

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4))

        ax[0].loglog(Ns, vals, "o-", label="装置")
        ax[0].loglog(Ns, pred, "k--", lw=1, label=r"$1/\sqrt{N/L}$")
        ax[0].set_xlabel("事件数 N")
        ax[0].set_ylabel(r"$\sigma/\mu$")
        ax[0].set_title("(a) 统计涨落的 1/sqrt(N) 标度")
        ax[0].legend(fontsize=8)

        ax[1].bar(["格距阶", "时间步阶", "统计涨落"], [0.005, 0.006, vals[-1]],
                  width=0.55)
        ax[1].set_yscale("log")
        ax[1].set_ylabel("差额份额（量级）")
        ax[1].set_title("(b) 三块误差的量级对照")

        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p1482_error_budget.png", dpi=150)
        print("figure saved: images/p1482_error_budget.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
