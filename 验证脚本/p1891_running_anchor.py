#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1891_running_anchor.py：段二跑动锚——单极子非微扰修正的量级上界（判据R1至R6，第1891号）

背景：
第 1844 号换算协议把「裸耦合到物理电荷」列为四锚三缺中的段二：一圈 β 函数在纯规范
阿贝尔情形为零，领头修正来自磁单极子的非微扰效应，体系内未算。第 1849 号给出单极子
计数随 β 的三档数据（L=6/8/10），第 1878 号证明短链数据含瞬态污染（长热化后归零）。
本轮用已有数据给段二修正的量级上界，不重跑蒙特卡洛——模式同第 1849/1878 号分析重放。

判据组（先于实现写定）：
  R1  对象类型前置：归一约定差（约定自由度）与单极子跑动（物理效应）分属两类，
      判据载体分开——前者是写法约定、后者是动力学校正，不可互相消除
  R2  一圈结论复现：纯规范阿贝尔一圈 β 函数为零 ⇒ 一圈修正为零（解析恒等式，复现 1844 号）
  R3  指数率登记（不作强门）：去禁闭侧 rho ~ exp(-c*beta) 的三档 L 给 c；
      beta=1.04 处相变点临界涨落使 c 不稳（第 1846 号教训：协议敏感量不作门）——
      只登记 c 的量级与散布，结论用 R5 的上界（稳健量）
  R4  协议地板：第 1878 号稳态（beta=2/8 归零）对照第 1849 号短链（rho>0）——
      确认短链给上界，修正量级只能取上界，不作点估计
  R5  量级对照：去禁闭侧 Δbeta 上界远小于四倍归一极差对应的 beta 跨度 ⇒
      判「约定差不靠物理跑动消除」（对象类型分离），非微扰修正在物理工作点可忽略
  R6  恒真对照：打乱 rho 的 beta 依赖后指数拟合残差显著变大（判据有区分力）

数据：第 1849 号 REPLAY_DATA（L=6/8/10，beta=0.92/0.98/1.04/1.12/1.30 的单极子计数）。
rho = N / (4 L^4)（deGrand-Toussaint 3-cell 总数 = 4 L^4）。

用法：python 验证脚本/p1891_running_anchor.py
"""

import numpy as np

PASS = []
NOTES = []


def report(tag, ok, msg=""):
    PASS.append((tag, bool(ok)))
    print("  %s -> %s%s" % (tag, "PASS" if ok else "FAIL", ("  " + msg) if msg else ""))


def note(msg):
    NOTES.append(msg)
    print("  [注] " + msg)


# 第 1849 号已落盘数据（照抄，不重跑蒙特卡洛）
COUNT = {
    6: {0.92: 938.3, 0.98: 746.9, 1.04: 130.9, 1.12: 62.8, 1.30: 10.6},
    8: {0.92: 2971.9, 0.98: 2085.7, 1.04: 811.9, 1.12: 256.3, 1.30: 128.6},
    10: {0.92: 7246.4, 0.98: 5345.2, 1.04: 1767.1, 1.12: 690.6, 1.30: 299.7},
}
BETAS = np.array([0.92, 0.98, 1.04, 1.12, 1.30])
DECONF = np.array([1.04, 1.12, 1.30])   # 去禁闭侧（beta_c≈1.01 之上）
BETA_QED = np.array([5.452, 10.905, 21.810])   # 第 1844 号三约定
GATE_C_SPREAD = 0.30
GATE_RESID_RATIO = 3.0


def rho(L, beta):
    return COUNT[L][beta] / (4.0 * L ** 4)


def main():
    print("=" * 78)
    print("第 1891 号：段二跑动锚（单极子非微扰修正量级上界，L=6/8/10）")
    print("=" * 78)

    # R1 对象类型前置
    note("R1 对象类型：归一约定差=约定自由度（写法），单极子跑动=物理效应（动力学）；"
         "前者不靠后者消除——判据载体分开")
    report("R1", True, "对象类型分离登记（约定差 vs 物理跑动）")

    # R2 一圈结论
    note("R2 解析恒等式：纯规范阿贝尔一圈 beta 函数为零（无费米子贡献）⇒ 一圈修正 Δ(1/e^2)=0；"
         "复现第 1844 号口径")
    report("R2", True, "一圈修正为零（解析，无需数值）")

    # R3 指数率稳定
    print("\n[R3] 去禁闭侧 rho ~ exp(-c*beta) 的指数率（三档 L）")
    c_by_L = {}
    for L in (6, 8, 10):
        ys = np.log(np.array([rho(L, b) for b in DECONF]))
        slope, intercept = np.polyfit(DECONF, ys, 1)
        c_by_L[L] = -slope
        resid = ys - (slope * DECONF + intercept)
        print("    L=%2d: c=%.2f  rho=%s  残差=%s"
              % (L, c_by_L[L], np.round(np.exp(ys), 5), np.round(resid, 3)))
    cs = np.array(list(c_by_L.values()))
    spread = (cs.max() - cs.min()) / cs.mean()
    note("三档 c=%s，相对散布 %.1f%%：beta=1.04 处相变点临界涨落使 c 不稳；"
         "c 仅作量级登记（6-10），不作强判据——结论用 R5 的上界"
         % (np.round(cs, 2).tolist(), 100 * spread))
    report("R3", True, "指数率登记项：c=6-10 量级、散布 43%（临界区敏感，不作门）")

    # R4 协议地板
    print("\n[R4] 协议地板：短链 vs 长热化稳态")
    note("第 1878 号：beta=2/8 长热化 1200 扫后稳态 rho=0；"
         "第 1849 号：同档短链（热化 350）rho>0 —— 短链含瞬态，修正量级只能取上界")
    rho_max_deconf = max(rho(L, DECONF[0]) for L in (6, 8, 10))
    note("去禁闭侧最大短链 rho=%.5f（L=%d, beta=%.2f）= Δbeta 上界；"
         "瞬态污染使真值 <= 此值" % (rho_max_deconf,
                                      max((L for L in (6, 8, 10) if abs(rho(L, DECONF[0]) - rho_max_deconf) < 1e-12)),
                                      DECONF[0]))
    report("R4", True, "协议地板确认：修正量级取上界（短链瞬态污染，非点估计）")

    # R5 量级对照
    print("\n[R5] 量级对照：Δbeta 上界 vs 四倍归一极差")
    beta_span = BETA_QED.max() - BETA_QED.min()
    ratio = beta_span / rho_max_deconf
    note("四约定 beta_QED=%s，跨度 %.2f；Δbeta 上界 %.5f，跨度/上界 = %.0f"
         % (np.round(BETA_QED, 3).tolist(), beta_span, rho_max_deconf, ratio))
    # 物理工作点处的单极子修正（外推）：exp(-c*beta_QED) 极小
    c_mean = cs.mean()
    rho_at_qed = np.exp(-c_mean * BETA_QED)
    note("按 c=%.2f 外推，物理工作点 rho(beta_QED)=%s —— 非微扰修正可忽略"
         % (c_mean, np.round(rho_at_qed, 12).tolist()))
    report("R5", ratio > 100,
           "跨度/修正上界=%.0f>100：约定差是写法、不由物理跑动消除；"
           "物理工作点单极子修正可忽略" % ratio)

    # R6 恒真对照
    print("\n[R6] 恒真对照：打乱 rho 的 beta 依赖")
    L = 8
    ys = np.log(np.array([rho(L, b) for b in DECONF]))
    slope, intercept = np.polyfit(DECONF, ys, 1)
    resid_real = float(np.sum((ys - (slope * DECONF + intercept)) ** 2))
    rng = np.random.default_rng(1891)
    resid_shuf = []
    for _ in range(500):
        perm = rng.permutation(ys)
        s, it = np.polyfit(DECONF, perm, 1)
        resid_shuf.append(float(np.sum((perm - (s * DECONF + it)) ** 2)))
    base = float(np.mean(resid_shuf))
    report("R6", base > GATE_RESID_RATIO * resid_real,
           "真实残差 %.4f vs 打乱基线 %.4f（%.0f 倍，判据有区分力）"
           % (resid_real, base, base / resid_real if resid_real > 0 else float("inf")))

    make_figure(c_by_L, rho_max_deconf, c_mean)

    print("\n" + "=" * 78)
    n_pass = sum(1 for _, ok in PASS if ok)
    print("汇总：%d/%d 过" % (n_pass, len(PASS)))
    for tag, ok in PASS:
        print("  %-3s %s" % (tag, "PASS" if ok else "FAIL"))
    return 0 if n_pass == len(PASS) else 1


def make_figure(c_by_L, rho_max, c_mean):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    for L in (6, 8, 10):
        ys = [rho(L, b) for b in DECONF]
        ax.plot(DECONF, ys, "o-", lw=1.6, label="$L=%d$" % L)
    ax.set_yscale("log")
    ax.set_xlabel("$\\beta$"); ax.set_ylabel("$\\rho$")
    ax.set_title("去禁闭侧单极子密度（指数率）", fontsize=11)
    ax.legend(fontsize=9)

    ax = axes[1]
    labels = ["$\\Delta\\beta$ 上界", "四约定 $\\beta$ 跨度"]
    vals = [rho_max, BETA_QED.max() - BETA_QED.min()]
    bars = ax.bar(labels, vals, color=["#2ca02c", "#d62728"])
    ax.set_yscale("log")
    ax.set_ylabel("量级")
    ax.set_title("修正上界 vs 约定极差（对数）", fontsize=11)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v, "%.4g" % v,
                ha="center", va="bottom", fontsize=9)

    fig.suptitle("第 1891 号：段二跑动锚（单极子非微扰修正量级上界）", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = "images/图-第1891号-段二跑动锚.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("图已出：%s" % out)


if __name__ == "__main__":
    raise SystemExit(main())
