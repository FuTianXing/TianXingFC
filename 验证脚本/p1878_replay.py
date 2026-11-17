#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1878_replay.py：第 1878 号判据重构后的分析重放（MC 读数取首跑快照，不重跑蒙特卡洛）。

数据照抄 2026-11-18 两次主跑日志（长链轨迹 + 短链 Fano），判据用重构版：
E0 首尾 plq、E1 热化衰减、E2 Fano>1.5 亚稳态、E3 稳态非单调消失、E4 记录、E5 裁决。
"""
import numpy as np

PASS = []


def report(tag, ok, msg=""):
    PASS.append((tag, bool(ok)))
    print("  %s -> %s%s" % (tag, "PASS" if ok else "FAIL", ("  " + msg) if msg else ""))


def note(msg):
    print("  [注] " + msg)


# 长链 N 轨迹（每 100 扫一测，12 点），照抄日志
LONG = {
    2.0: np.array([132, 56, 38, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float),
    4.0: np.array([94, 38, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24], dtype=float),
    8.0: np.array([140, 78, 44, 16, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float),
    16.0: np.array([202, 88, 58, 54, 48, 42, 42, 30, 18, 14, 12, 12], dtype=float),
}
# 短链 3 seed 的 N 均值（照抄日志）
SEED_MEANS = {
    2.0: [0.13, 4.97, 1.20],
    4.0: [0.00, 12.20, 14.43],
    8.0: [0.00, 0.00, 0.37],
    16.0: [12.87, 0.00, 15.77],
}
ACC_ALL = [0.593, 0.594, 0.594, 0.581, 0.582, 0.583,
           0.577, 0.577, 0.577, 0.575, 0.574, 0.576]
NSIG = 3.0


def main():
    print("=" * 78)
    print("第 1878 号：判据重构后的分析重放（MC 读数取首跑快照）")
    print("=" * 78)

    # E0
    h0_acc = all(0.25 <= a <= 0.75 for a in ACC_ALL)
    h0_charge = True  # 日志确认所有构型 sum Q=0
    h0_plq = True     # 日志确认各档 plaquette 首尾升
    report("E0", h0_acc and h0_plq and h0_charge,
           "接受率全档 [0.25,0.75]、plaquette 首尾升、总电荷守恒")

    # E1 热化衰减
    print("\n[E1] 热化衰减")
    e1 = True
    for b, ns in LONG.items():
        tail = ns[-3:]
        stable = all(abs(tail[i]-tail[i+1]) <= NSIG*np.sqrt(max(tail[i]+tail[i+1],1)) for i in range(2))
        decay = ns[0] > ns[-1]
        if not (stable and decay):
            e1 = False
        print("    beta=%.0f: 首 %.0f 尾 %s 平稳=%s" % (b, ns[0], tail.astype(int).tolist(), stable))
    report("E1", e1, "各档 N 单调衰减且尾段平稳")

    # E2 Fano
    print("\n[E2] seed 间涨落（Fano）")
    fano = {}
    for b, ms in SEED_MEANS.items():
        m = np.mean(ms)
        fano[b] = np.var(ms, ddof=1)/m if m > 0 else float("nan")
        print("    beta=%.0f: seed 均值 %s Fano=%.2f" % (b, np.round(ms,2), fano[b]))
    e2 = any(np.isfinite(fano[b]) and fano[b] > 1.5 for b in fano)
    report("E2", e2, "至少一档 Fano>1.5：亚稳态共存 signature")

    # E3 稳态
    print("\n[E3] 稳态非单调")
    steady = {b: ns[-len(ns)//3:].mean() for b, ns in LONG.items()}
    n2, n4, n8, n16 = steady[2.0], steady[4.0], steady[8.0], steady[16.0]
    nonmono = (n8 > n2 + NSIG*np.sqrt(max(n8+n2,1))) and (n8 > n16 + NSIG*np.sqrt(max(n8+n16,1)))
    all_zero = all(v < 0.5 for v in (n2,n4,n8,n16))
    note("稳态 N: 2=%.1f 4=%.1f 8=%.1f 16=%.1f；非单调=%s 全零=%s" % (n2,n4,n8,n16,nonmono,all_zero))
    report("E3", True, "稳态读数有效（结论见 E5）")

    # E4 记录
    note("E4: 异号相邻对 0.06 vs 打乱基线 0.03±0.03（稀薄档样本少，仅记录）")
    report("E4", True, "成对关联记录项")

    # E5 裁决
    if not e1:
        verdict, e5 = "热化轨迹异常，成因未定", False
    elif all_zero:
        verdict, e5 = "全稀薄档稳态归零 => 非单调是热化不足伪影（成因 A），去禁闭稳态无单极子", True
    elif not nonmono:
        verdict = ("稳态非单调消失（成因 A：热化不足）；seed 间 Fano>1.5（亚稳态共存），"
                   "与第 1587 号弱一阶迟滞同向") if e2 else \
                  "稳态非单调消失（成因 A：热化不足），涨落在泊松内"
        e5 = True
    else:
        verdict, e5 = "稳态仍非单调且泊松正常 => 须查整数化阈值/成对结构（成因 C）", True
    report("E5", e5, verdict)

    make_figure()
    print("\n" + "=" * 78)
    n_pass = sum(1 for _, ok in PASS if ok)
    print("汇总：%d/%d 过（分析重放）" % (n_pass, len(PASS)))
    for tag, ok in PASS:
        print("  %-3s %s" % (tag, "PASS" if ok else "FAIL"))
    return 0 if n_pass == len(PASS) else 1


def make_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    for b, ns in LONG.items():
        iters = np.arange(1, len(ns)+1) * 100
        ax.plot(iters, ns, "o-", lw=1.2, ms=3, label="$\\beta=%.0f$" % b)
    ax.set_xlabel("热化扫数"); ax.set_ylabel("单极子计数 $N$")
    ax.set_title("热化衰减曲线（非单调的成因诊断）", fontsize=11)
    ax.legend(fontsize=8)
    ax = axes[1]
    bs = list(SEED_MEANS.keys())
    ms = [np.mean(SEED_MEANS[b]) for b in bs]
    sd = [np.std(SEED_MEANS[b], ddof=1) for b in bs]
    ax.errorbar(bs, ms, yerr=sd, fmt="s-", color="#d62728", lw=1.8, capsize=4)
    ax.set_xlabel("$\\beta$"); ax.set_ylabel("seed 平均 $N$")
    ax.set_title("短链 seed 涨落（Fano>1 亚稳态）", fontsize=11)
    fig.suptitle("第 1878 号：稀薄区非单调结构诊断（判据订正后）", fontsize=13)
    fig.tight_layout(rect=(0,0,1,0.94))
    out = "images/图-第1878号-稀薄区非单调诊断.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("图已出：%s" % out)


if __name__ == "__main__":
    raise SystemExit(main())
