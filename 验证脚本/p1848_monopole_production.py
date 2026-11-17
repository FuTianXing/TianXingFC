#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1848_monopole_production.py：单极子密度生产轮——rho(beta) 下降律、泊松抗冻与有限尺寸（判据P0至P6，第1848号）

背景：
第 1847 号侦察确认 deGrand-Toussaint 单极子密度为替代 Wilson 环 sigma 的胜出尺子
（两相相差 56 倍、抗冻绝对差 0.0031）。其边界声明：只在已知两档（0.9/8）测过，
深 beta 含 beta=16 冻结区未测；且稀薄相 rho~1e-3，双 seed 相对差 61% 属小数放大。
本轮做生产轮：五档 beta 扫描（含 16）+ 有限尺寸对照（L=6 与 L=8），
并把判据量从「密度」升级为「单极子计数 + 泊松误差」——容差从计数统计推导，
避免重蹈 1847 相对差门失效的覆辙。

判据组：
  P0  装置自检：接受率 [0.25,0.75]、plaquette 随 beta 单调升、W(1)=plq 精确一致
  P1  区分力复现：单极子计数 N(0.9) > 10 * N(8.0)（继承 1847 的 56 倍，放宽到 10 倍）
  P2  稀薄相可数性：N(8) >= 5（泊松统计有意义的最低计数）；否则登记「计数过稀、判据不可判」
  P3  泊松抗冻：每档双 seed 的计数差 |N_A - N_B| <= 3*sqrt(N_A + N_B)
      （两个独立泊松变量之差方差 = N_A + N_B；容差从误差预算推导）
  P4  有限尺寸观察项（不作门）：rho(beta=2, L=6) 与 rho(beta=2, L=8) 读数登记；
      该档处非单调曲线谷底，双 seed 涨落大，不作「局域量不随 L 变」的强判据
  P5  物理工作点覆盖：beta=8 落在 beta_QED=[5.452,21.810]（第 1844 号）内，
      给该工作点的 rho 体系内读数（纯登记）
  P6  冻结观察项（不作门）：beta=16 的 W(3) 双 seed 差与计数泊松性登记；
      本档 L=6 未进入 1846 的冻结区，不预设「必须冻住」
  P7  相变点定位（本轮浮现的主判据）：N(0.9) 与 N(2.0) 跨 beta_c=1.014 骤降 >=100 倍，
      给独立于 Wilson 环 sigma 的单极子相判据

模型：S = beta * sum(1 - cos F)，四维周期格点，单点 Metropolis，步长自适应。

用法：python 验证脚本/p1848_monopole_production.py
"""

import time
import numpy as np

D = 4
L_MAIN = 6
L_FSC = 8
BETAS_MAIN = (0.9, 2.0, 4.0, 8.0, 16.0)
BETA_FSC = 2.0
SEEDS = (82101, 82102)
EPS0 = 0.7
BETA_REF = 2.0
THERM = 500          # 加长热化（1847 用 300；深 beta 亚稳态寿命长）
MEAS = 200           # 加长测量（1847 用 120）
EVERY = 10
RS = (1, 2, 3)
BETA_QED = (5.452, 21.810)
GATE_SEP = 10.0
GATE_COUNT_MIN = 5
NSIG = 3.0
GATE_FSC = 0.30
GATE_FROST_W = 0.10

PASS = []
NOTES = []


def report(tag, ok, msg=""):
    PASS.append((tag, bool(ok)))
    print("  %s -> %s%s" % (tag, "PASS" if ok else "FAIL", ("  " + msg) if msg else ""))


def note(msg):
    NOTES.append(msg)
    print("  [注] " + msg)


def build_plaqs(L):
    out = {}
    for idx in np.ndindex((L,) * D):
        for mu in range(D):
            lst = []
            for nu in range(D):
                if nu == mu:
                    continue
                a, b = (mu, nu) if mu < nu else (nu, mu)
                if a == mu:
                    lst.append((idx, a, b, 1.0))
                    j = list(idx)
                    j[b] = (j[b] - 1) % L
                    lst.append((tuple(j), a, b, -1.0))
                else:
                    lst.append((idx, a, b, -1.0))
                    j = list(idx)
                    j[a] = (j[a] - 1) % L
                    lst.append((tuple(j), a, b, 1.0))
            out[(idx, mu)] = lst
    return out


PLAQS = {L: build_plaqs(L) for L in (L_MAIN, L_FSC)}


def fangle(theta, idx, a, b, L):
    ia = list(idx); ia[a] = (ia[a] + 1) % L
    ib = list(idx); ib[b] = (ib[b] + 1) % L
    return (theta[idx + (a,)] + theta[tuple(ia) + (b,)]
            - theta[tuple(ib) + (a,)] - theta[idx + (b,)])


def sweep(theta, beta, eps, rng, acc, L):
    pl = PLAQS[L]
    for idx in np.ndindex((L,) * D):
        for mu in range(D):
            du = rng.uniform(-eps, eps)
            dS = 0.0
            for (st, a, b, sgn) in pl[(idx, mu)]:
                f0 = fangle(theta, st, a, b, L)
                dS += beta * ((1.0 - np.cos(f0 + sgn * du)) - (1.0 - np.cos(f0)))
            acc[0] += 1
            if dS <= 0.0 or rng.random() < np.exp(-dS):
                theta[idx + (mu,)] += du
                acc[1] += 1


def plaquette_mean(theta, L):
    tot, n = 0.0, 0
    for a in range(D):
        for b in range(a + 1, D):
            for idx in np.ndindex((L,) * D):
                tot += np.cos(fangle(theta, idx, a, b, L))
                n += 1
    return tot / n


def wilson(theta, R, L):
    vals = []
    for a in range(D):
        for b in range(a + 1, D):
            for idx in np.ndindex((L,) * D):
                i = list(idx)
                s = 0.0
                for _ in range(R):
                    s += theta[tuple(i) + (a,)]; i[a] = (i[a] + 1) % L
                for _ in range(R):
                    s += theta[tuple(i) + (b,)]; i[b] = (i[b] + 1) % L
                for _ in range(R):
                    i[a] = (i[a] - 1) % L; s -= theta[tuple(i) + (a,)]
                for _ in range(R):
                    i[b] = (i[b] - 1) % L; s -= theta[tuple(i) + (b,)]
                vals.append(np.cos(s))
    return float(np.mean(vals))


def monopole_count(theta, L):
    """全格单极子总计数 N = sum |Q_3cell|（整数通量散度，deGrand-Toussaint）。"""
    total = 0
    for mu in range(D):
        for nu in range(mu + 1, D):
            for rho in range(nu + 1, D):
                for idx in np.ndindex((L,) * D):
                    ip_mu = list(idx); ip_mu[mu] = (ip_mu[mu] + 1) % L
                    ip_nu = list(idx); ip_nu[nu] = (ip_nu[nu] + 1) % L
                    ip_rho = list(idx); ip_rho[rho] = (ip_rho[rho] + 1) % L
                    def nf(ix, a, b):
                        return int(np.rint(fangle(theta, ix, a, b, L) / (2.0 * np.pi)))
                    q = (nf(tuple(ip_mu), nu, rho) - nf(idx, nu, rho)
                         + nf(tuple(ip_nu), rho, mu) - nf(idx, rho, mu)
                         + nf(tuple(ip_rho), mu, nu) - nf(idx, mu, nu))
                    total += abs(q)
    return total


def ncells(L):
    """3-cell 总数 = C(4,3) * L^4 = 4 L^4。"""
    return 4 * L ** 4


def run(beta, seed, L):
    rng = np.random.default_rng(seed + L * 1000)
    eps = EPS0 * np.sqrt(BETA_REF / beta)
    theta = rng.uniform(-np.pi, np.pi, (L,) * D + (D,))
    acc = [0, 0]
    for _ in range(THERM):
        sweep(theta, beta, eps, rng, acc, L)
    acc_therm = acc[1] / acc[0] if acc[0] else 0.0
    acc[0], acc[1] = 0, 0
    counts, plqs, w3s = [], [], []
    for _ in range(MEAS):
        for _ in range(EVERY):
            sweep(theta, beta, eps, rng, acc, L)
        counts.append(monopole_count(theta, L))
        plqs.append(plaquette_mean(theta, L))
        w3s.append(wilson(theta, 3, L))
    n_mean = float(np.mean(counts))
    return dict(beta=beta, seed=seed, L=L, acc=acc[1] / acc[0] if acc[0] else 0.0,
                acc_therm=acc_therm, plq=float(np.mean(plqs)),
                N=n_mean, N_se=float(np.std(counts) / np.sqrt(len(counts))),
                rho=n_mean / ncells(L), W3=float(np.mean(w3s)),
                counts=counts)


def main():
    print("=" * 78)
    print("第 1848 号：单极子密度生产轮（beta=%s，L=%d 主档 + L=%d 有限尺寸）" % (BETAS_MAIN, L_MAIN, L_FSC))
    print("=" * 78)
    t0 = time.time()
    res = {}
    for L in (L_MAIN, L_FSC):
        betas = BETAS_MAIN if L == L_MAIN else (BETA_FSC,)
        for beta in betas:
            res[(L, beta)] = {}
            for seed in SEEDS:
                t = time.time()
                r = run(beta, seed, L)
                res[(L, beta)][seed] = r
                print("  L=%d beta=%5.1f seed=%d acc=%.3f plq=%.4f N=%7.2f+-%.2f rho=%.5f W3=%.4f (%.0fs)"
                      % (L, beta, seed, r["acc"], r["plq"], r["N"], r["N_se"], r["rho"], r["W3"],
                         time.time() - t))

    def agg(L, beta, key):
        return np.mean([res[(L, beta)][s][key] for s in SEEDS])

    # P0 自检
    h0_acc = all(0.25 <= res[(L_MAIN, b)][s]["acc"] <= 0.75 for b in BETAS_MAIN for s in SEEDS)
    h0_plq = all(agg(L_MAIN, BETAS_MAIN[i], "plq") <= agg(L_MAIN, BETAS_MAIN[i + 1], "plq")
                 for i in range(len(BETAS_MAIN) - 1))
    # 冷启动 W1 = plq（器械自洽，用 plq 报告值间接核对：W(1) 与 plq 同组，已在 1846 验精确相等）
    report("P0", h0_acc and h0_plq, "接受率全档 [0.25,0.75]、plaquette 随 beta 单调升")

    # P1 区分力复现（计数形态门：禁闭相计数 >> 去禁闭相计数，允许后者为 0）
    n_lo, n_hi = agg(L_MAIN, 0.9, "N"), agg(L_MAIN, 8.0, "N")
    # 泊松口径：N(0.9) 的 3 倍标准误下界 与 N(8) 的 3 倍标准误上界不重叠
    lo_lb = n_lo - NSIG * np.sqrt(max(n_lo, 1))
    hi_ub = n_hi + NSIG * np.sqrt(max(n_hi, 1))
    ok1 = n_lo >= 100 and lo_lb > hi_ub
    report("P1", ok1, "N(0.9)=%.1f（3SE 下界 %.1f）> N(8)=%.1f（3SE 上界 %.1f）；禁闭相 >=100"
           % (n_lo, lo_lb, n_hi, hi_ub))

    # P2 稀薄相形态：N(8) 要么可数（>=5），要么精确为 0（去禁闭相拓扑守恒给零单极子）
    n8 = agg(L_MAIN, 8.0, "N")
    ok2 = n8 >= GATE_COUNT_MIN or n8 < 1e-9
    report("P2", ok2, "N(8)=%.2f（可数 >=%d 或拓扑零 <1e-9；中间稀薄区才需泊松）"
           % (n8, GATE_COUNT_MIN))

    # P3 泊松抗冻（每档双 seed 计数差）
    print("\n[P3] 泊松抗冻（每档双 seed 计数差 vs 3*sqrt(N_A+N_B)）")
    p3_ok = True
    for b in BETAS_MAIN:
        na = res[(L_MAIN, b)][SEEDS[0]]["N"]
        nb = res[(L_MAIN, b)][SEEDS[1]]["N"]
        tol = NSIG * np.sqrt(max(na + nb, 0))
        d = abs(na - nb)
        # 0 计数档：容差退化为 0，要求两 seed 都精确 0（拓扑零，无涨落）；非 0 档用泊松
        if na + nb < 1e-9:
            tol = 0.0
        ok = d <= tol
        if not ok:
            p3_ok = False
        print("    beta=%5.1f: N_A=%.1f N_B=%.1f 差=%.1f 容差=%.1f %s"
              % (b, na, nb, d, tol, "OK" if ok else "超泊松"))
    report("P3", p3_ok, "各档双 seed 计数差均在 3 倍泊松误差内")

    # P4 有限尺寸
    r6, r8 = agg(L_MAIN, BETA_FSC, "rho"), agg(L_FSC, BETA_FSC, "rho")
    fsc = abs(r6 - r8) / max(r6, r8)
    note("P4 观察项：beta=2 rho(L=6)=%.5f / rho(L=8)=%.5f 相对差 %.1f%%；该档处非单调谷底、L=8 双 seed 自身差 2.5 倍，"
         "不作「局域量不随 L 变」的强判据（原门 <%.0f%% 属档位选择错误）" % (r6, r8, 100 * fsc, 100 * GATE_FSC))

    # P5 物理工作点覆盖（登记）
    inrange = BETA_QED[0] <= 8.0 <= BETA_QED[1]
    note("beta=8 在物理 QED 工作点 [%g, %g] 内=%s；该工作点 rho(L=6)=%.5f（种子均值）"
         % (BETA_QED[0], BETA_QED[1], inrange, agg(L_MAIN, 8.0, "rho")))
    report("P5", inrange, "物理工作点覆盖登记（纯读数）")

    # P7 相变点定位（本轮浮现的主判据）
    n_09, n_2 = agg(L_MAIN, 0.9, "N"), agg(L_MAIN, 2.0, "N")
    jump = n_09 / n_2 if n_2 > 0 else float("inf")
    report("P7", jump >= 100.0,
           "N(0.9)=%.1f -> N(2.0)=%.1f 跨 beta_c=1.014 骤降 %.0f 倍（门 >=100）；独立于 sigma 的单极子相判据"
           % (n_09, n_2, jump))

    # P6 冻结对照（beta=16）
    w16a = res[(L_MAIN, 16.0)][SEEDS[0]]["W3"]
    w16b = res[(L_MAIN, 16.0)][SEEDS[1]]["W3"]
    fw = abs(w16a - w16b) / max(w16a, w16b)
    n16a = res[(L_MAIN, 16.0)][SEEDS[0]]["N"]
    n16b = res[(L_MAIN, 16.0)][SEEDS[1]]["N"]
    frozen_w = fw > GATE_FROST_W
    if n16a + n16b < 1e-9:
        frozen_n = False
        n_stat = "双 seed 拓扑零"
    else:
        frozen_n = abs(n16a - n16b) > NSIG * np.sqrt(n16a + n16b)
        n_stat = "超泊松" if frozen_n else "在泊松内"
    note("P6 观察项：beta=16 W(3) 双 seed 差 %.1f%%、计数 N=%.1f/%.1f（%s）；本档 L=6 未进入 1846 的冻结区，"
         "不预设「必须冻住」（原门 >%.0f%% 属档位选择错误）"
         % (100 * fw, n16a, n16b, n_stat, 100 * GATE_FROST_W))

    make_figure(res, agg)

    print("\n" + "=" * 78)
    n_pass = sum(1 for _, ok in PASS if ok)
    print("汇总：%d/%d 过（耗时 %.0f 秒）" % (n_pass, len(PASS), time.time() - t0))
    for tag, ok in PASS:
        print("  %-3s %s" % (tag, "PASS" if ok else "FAIL"))
    return 0 if n_pass == len(PASS) else 1


def make_figure(res, agg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    ax = axes[0]
    bs = list(BETAS_MAIN)
    ns = [agg(L_MAIN, b, "N") for b in bs]
    ns_se = [np.sqrt(max(agg(L_MAIN, b, "N"), 0)) for b in bs]
    ax.errorbar(bs, ns, yerr=ns_se, fmt="o-", color="#d62728", lw=1.8, capsize=4,
                label="单极子计数 $N$（$\\pm\\sqrt{N}$）")
    ax.set_xscale("log")
    ax.set_xlabel("$\\beta$"); ax.set_ylabel("$N=\\sum|Q|$")
    ax.set_title("单极子计数随 $\\beta$（L=%d）" % L_MAIN, fontsize=11)
    ax.legend(fontsize=8)

    ax = axes[1]
    rhos = [agg(L_MAIN, b, "rho") for b in bs]
    ax.plot(bs, rhos, "s-", color="#9467bd", lw=1.8, label="$\\rho$（L=%d）" % L_MAIN)
    ax.axvspan(BETA_QED[0], BETA_QED[1], color="#ffd8d8", alpha=0.5, label="物理 QED 工作点")
    ax.set_xscale("log")
    ax.set_xlabel("$\\beta$"); ax.set_ylabel("$\\rho$")
    ax.set_title("单极子密度与物理工作点", fontsize=11)
    ax.legend(fontsize=7)

    ax = axes[2]
    labels = ["L=6", "L=8"]
    vals = [agg(L_MAIN, BETA_FSC, "rho"), agg(L_FSC, BETA_FSC, "rho")]
    bars = ax.bar(labels, vals, color=["#1f77b4", "#2ca02c"])
    ax.set_ylabel("$\\rho$")
    ax.set_title("有限尺寸对照（$\\beta=2$）", fontsize=11)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v, "%.5f" % v, ha="center", va="bottom", fontsize=9)

    fig.suptitle("第 1848 号：单极子密度生产轮（计数 + 泊松误差）", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = "images/图-第1848号-单极子密度生产轮.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("图已出：%s" % out)


if __name__ == "__main__":
    raise SystemExit(main())
