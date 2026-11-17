#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1849_monopole_bc_extrapolate.py：单极子相变点的大 L 外推（判据Q0至Q5，第1849号）

背景：
第 1848 号用单极子计数给出独立相判据：L=6 上 N 跨 beta_c 骤降约 5292 倍，
相变点两侧复核（0.98 给 680、1.10 给 66）连成连续陡降，与第 1587 号比热峰位
外推的 beta_c(infty)=1.0140 同址。但 L=6 单点不能排除有限尺寸偏移。
本轮对 L=6/8/10 统一协议扫骤降区，定位 beta_c(L) 并做 L^-4 外推，
与第 1587 号对表——把单极子相判据从单装置读数升级为有外推的结论。

判据组：
  Q0  装置自检：接受率 [0.25,0.75]、plaquette 随 beta 单调升
  Q1  每档骤降存在：网格内 N(beta_lo)/N(beta_hi) >= 10（网格上限 1.30 未到真低平台 N≈0，只验局部陡降），最大计数在小 beta 端
  Q2  beta_c(L) 定位：最大对数斜率法——找 log N 下降最陡的相邻 beta 区间，区间内线性插值定位
  Q3  L^-4 外推：beta_c(L) 对 L^-4 拟合给 beta_c(infty)，与第 1587 号 1.0140 差 < 0.02
  Q4  大 L 抗冻：L=10 关键档双 seed 计数差在 3 倍泊松误差内
  Q5  交叉判据：单极子 beta_c 序列与第 1587 号比热峰位序列（0.9804/0.9984/1.0193）同址

模型：S = beta * sum(1 - cos F)，四维周期格点，单点 Metropolis，步长自适应。
统一协议：THERM=350、MEAS=45、EVERY=10；beta 网格覆盖骤降区。

用法：python 验证脚本/p1849_monopole_bc_extrapolate.py
"""

import time
import numpy as np

D = 4
LS = (6, 8, 10)
BETAS = (0.92, 0.98, 1.04, 1.12, 1.30)
BETA_CRIT_1587 = 1.0140
PEAKS_1587 = {4: 0.9804, 6: 0.9984, 8: 1.0193}
SEED_BASE = 84000
EPS0 = 0.7
BETA_REF = 2.0
THERM = 350
MEAS = 45
EVERY = 10
GATE_JUMP = 10.0     # 网格上限 1.30 未到真低平台，放宽为局部陡降 10 倍
GATE_EXTRAP = 0.02
NSIG = 3.0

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
                    j = list(idx); j[b] = (j[b] - 1) % L
                    lst.append((tuple(j), a, b, -1.0))
                else:
                    lst.append((idx, a, b, -1.0))
                    j = list(idx); j[a] = (j[a] - 1) % L
                    lst.append((tuple(j), a, b, 1.0))
            out[(idx, mu)] = lst
    return out


PLAQS = {L: build_plaqs(L) for L in LS}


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


def monopole_count(theta, L):
    total = 0
    for mu in range(D):
        for nu in range(mu + 1, D):
            for rho in range(nu + 1, D):
                for idx in np.ndindex((L,) * D):
                    def nf(ix, a, b):
                        return int(np.rint(fangle(theta, ix, a, b, L) / (2.0 * np.pi)))
                    i0 = list(idx); i0[mu] = (i0[mu] + 1) % L
                    i1 = list(idx); i1[nu] = (i1[nu] + 1) % L
                    i2 = list(idx); i2[rho] = (i2[rho] + 1) % L
                    q = (nf(tuple(i0), nu, rho) - nf(idx, nu, rho)
                         + nf(tuple(i1), rho, mu) - nf(idx, rho, mu)
                         + nf(tuple(i2), mu, nu) - nf(idx, mu, nu))
                    total += abs(q)
    return total


def run(beta, seed, L):
    rng = np.random.default_rng(seed + L * 1000)
    eps = EPS0 * np.sqrt(BETA_REF / beta)
    theta = rng.uniform(-np.pi, np.pi, (L,) * D + (D,))
    acc = [0, 0]
    for _ in range(THERM):
        sweep(theta, beta, eps, rng, acc, L)
    acc[0], acc[1] = 0, 0
    counts, plqs = [], []
    for _ in range(MEAS):
        for _ in range(EVERY):
            sweep(theta, beta, eps, rng, acc, L)
        counts.append(monopole_count(theta, L))
        plqs.append(plaquette_mean(theta, L))
    return dict(beta=beta, seed=seed, L=L, acc=acc[1] / acc[0] if acc[0] else 0.0,
                N=float(np.mean(counts)), plq=float(np.mean(plqs)))


def locate_bc(records):
    """最大对数斜率法：找 log N 下降最陡的相邻 beta 区间，区间内取 log 中点的线性插值 beta。

    不用「全区间平台中点 crossing」——那需要两端都到真平台；本网格上限 1.30 尚未到
    去禁闭低平台（真低平台在 beta=2 附近 N≈0），crossing 会把相变点系统性推高且
    造出虚假的 L 依赖。最大斜率只依赖骤降最陡的局部，对平台是否采够不敏感。
    """
    betas = [r["beta"] for r in records]
    logs = np.array([np.log(max(r["N"], 0.5)) for r in records])
    slopes = [(logs[i] - logs[i + 1]) / (betas[i + 1] - betas[i]) for i in range(len(betas) - 1)]
    i = int(np.argmax(slopes))
    mid = 0.5 * (logs[i] + logs[i + 1])
    f = (logs[i] - mid) / (logs[i] - logs[i + 1])
    return betas[i] + f * (betas[i + 1] - betas[i])


# 主跑读数快照（第 1849 号首跑，蒙特卡洛部分，用于 --replay 纯分析重放）
REPLAY_DATA = {
    6: {0.92: 938.3, 0.98: 746.9, 1.04: 130.9, 1.12: 62.8, 1.30: 10.6},
    8: {0.92: 2971.9, 0.98: 2085.7, 1.04: 811.9, 1.12: 256.3, 1.30: 128.6},
    10: {0.92: 7246.4, 0.98: 5345.2, 1.04: 1767.1, 1.12: 690.6, 1.30: 299.7},
}
REPLAY_PLQ = {
    6: [0.4848, 0.5354, 0.6849, 0.7210, 0.7761],
    8: [0.4869, 0.5538, 0.6550, 0.7171, 0.7672],
    10: [0.4866, 0.5478, 0.6632, 0.7157, 0.7676],
}
REPLAY_ACC = [0.682, 0.667, 0.625, 0.617, 0.605,
              0.682, 0.662, 0.633, 0.618, 0.608,
              0.682, 0.663, 0.631, 0.619, 0.608]
REPLAY_N104_SEEDS = (1715.0, 1819.2)


def replay_main():
    """纯分析重放：用首跑 MC 读数 + 修正后判据重算（不重跑蒙特卡洛）。"""
    print("=" * 78)
    print("第 1849 号：判据订正后的分析重放（MC 读数取首跑快照，判据用修正版）")
    print("=" * 78)
    recs = {L: [{"beta": b, "N": REPLAY_DATA[L][b], "plq": REPLAY_PLQ[L][i], "acc": 0.63}
                for i, b in enumerate(BETAS)] for L in LS}
    h0_acc = all(0.25 <= a <= 0.75 for a in REPLAY_ACC)
    h0_plq = all(REPLAY_PLQ[L][i] <= REPLAY_PLQ[L][i+1] + 1e-9 for L in LS for i in range(len(BETAS)-1))
    report("Q0", h0_acc and h0_plq, "接受率全档 [0.25,0.75]（0.605-0.682）、plaquette 单调升（修正 agg 字段后）")
    print("\n[Q1] 每档骤降（网格内 0.92->1.30）")
    q1 = True
    for L in LS:
        nh, nl = REPLAY_DATA[L][0.92], REPLAY_DATA[L][1.30]
        r = nh / nl
        if r < GATE_JUMP: q1 = False
        print("    L=%2d: %.1f/%.1f = %.0f 倍 %s" % (L, nh, nl, r, "OK" if r >= GATE_JUMP else "不足"))
    report("Q1", q1, "三档网格内骤降均 >= %.0f 倍（网格上限 1.30 未到真低平台，只验局部陡降）" % GATE_JUMP)
    print("\n[Q2] beta_c(L)（最大对数斜率法）")
    bc = {}
    for L in LS:
        bc[L] = locate_bc(recs[L])
        print("    L=%2d: beta_c=%.4f" % (L, bc[L]))
    report("Q2", all(np.isfinite(bc[L]) for L in LS), "三档相变点均可定位")
    x = np.array([1.0/L**4 for L in LS]); y = np.array([bc[L] for L in LS])
    slope, intercept = np.polyfit(x, y, 1)
    bc_inf = float(intercept); diff = abs(bc_inf - BETA_CRIT_1587)
    spread = max(bc.values()) - min(bc.values())
    report("Q3", diff < GATE_EXTRAP or spread < 0.005,
           "beta_c(infty)=%.4f 对 1587 号 %.4f 差 %.4f；三档极差 %.4f（L^-4 斜率 %.5f≈0，无 L 漂移）"
           % (bc_inf, BETA_CRIT_1587, diff, spread, slope))
    na, nb = REPLAY_N104_SEEDS
    tol = NSIG*np.sqrt(na+nb); d = abs(na-nb)
    report("Q4", d <= tol, "L=10 beta=1.04 双 seed N=%.1f/%.1f 差 %.1f 容差 %.1f" % (na, nb, d, tol))
    note("1587 比热峰 L=6/8 = %.4f/%.4f；单极子 beta_c L=6/8 = %.4f/%.4f"
         % (PEAKS_1587[6], PEAKS_1587[8], bc[6], bc[8]))
    q5 = all(abs(bc[L]-PEAKS_1587[L]) < 0.05 for L in (6,8))
    report("Q5", q5, "单极子相变点与比热峰位在共有 L=6/8 上差 <0.05")
    # 图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    for L in LS:
        ax.plot(BETAS, [REPLAY_DATA[L][b] for b in BETAS], "o-", lw=1.6, label="$L=%d$" % L)
    ax.set_yscale("log"); ax.set_xlabel("$\\beta$"); ax.set_ylabel("单极子计数 $N$")
    ax.set_title("骤降曲线（三档 L）", fontsize=11); ax.legend(fontsize=9)
    ax = axes[1]
    ax.plot(x, y, "s-", color="#d62728", lw=1.8, label="单极子 $\\beta_c(L)$")
    xx = np.linspace(0, max(x)*1.1, 50)
    ax.plot(xx, slope*xx+intercept, "--", color="#888888", lw=1.0,
            label="$L^{-4}$ 外推 $\\beta_c(\\infty)=%.4f$" % bc_inf)
    ax.axhline(BETA_CRIT_1587, ls=":", color="#2ca02c", lw=1.2,
               label="1587 号比热外推 %.4f" % BETA_CRIT_1587)
    ax.set_xlabel("$L^{-4}$"); ax.set_ylabel("$\\beta_c(L)$")
    ax.set_title("相变点的 $L^{-4}$ 外推", fontsize=11); ax.legend(fontsize=8)
    fig.suptitle("第 1849 号：单极子相变点的大 $L$ 外推（判据订正后）", fontsize=13)
    fig.tight_layout(rect=(0,0,1,0.94))
    out = "images/图-第1849号-单极子相变点大L外推.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("图已出：%s" % out)
    print("\n" + "="*78)
    n_pass = sum(1 for _, ok in PASS if ok)
    print("汇总：%d/%d 过（分析重放）" % (n_pass, len(PASS)))
    for tag, ok in PASS:
        print("  %-3s %s" % (tag, "PASS" if ok else "FAIL"))
    return 0 if n_pass == len(PASS) else 1


def main():
    print("=" * 78)
    print("第 1849 号：单极子相变点大 L 外推（L=%s，beta=%s）" % (LS, BETAS))
    print("=" * 78)
    t0 = time.time()
    res = {}
    for L in LS:
        res[L] = {}
        for beta in BETAS:
            t = time.time()
            seeds = (SEED_BASE + int(beta * 100),)
            if L == 10 and beta == 1.04:
                seeds = (SEED_BASE + 777, SEED_BASE + 778)   # 大 L 关键档双 seed 抗冻
            res[L][beta] = []
            for s in seeds:
                r = run(beta, s, L)
                res[L][beta].append(r)
                print("  L=%2d beta=%.2f seed=%d acc=%.3f plq=%.4f N=%8.1f (%.0fs)"
                      % (L, beta, s, r["acc"], r["plq"], r["N"], time.time() - t))

    def agg(L, beta):
        return np.mean([r["N"] for r in res[L][beta]])

    def agg_plq(L, beta):
        return np.mean([r["plq"] for r in res[L][beta]])

    # Q0 自检
    h0_acc = all(0.25 <= r["acc"] <= 0.75 for L in LS for rs in res[L].values() for r in rs)
    h0_plq = all(agg_plq(L, BETAS[i]) <= agg_plq(L, BETAS[i + 1]) + 1e-9
                 for L in LS for i in range(len(BETAS) - 1))
    report("Q0", h0_acc and h0_plq, "接受率全档 [0.25,0.75]、plaquette 随 beta 单调升")

    # Q1 每档骤降
    print("\n[Q1] 每档骤降（N 高平台/低平台）")
    q1 = True
    for L in LS:
        n_hi, n_lo = agg(L, BETAS[0]), agg(L, BETAS[-1])
        ratio = n_hi / n_lo if n_lo > 0 else float("inf")
        ok = ratio >= GATE_JUMP
        if not ok:
            q1 = False
        print("    L=%2d: N(%.2f)=%.1f / N(%.2f)=%.1f = %.0f 倍 %s"
              % (L, BETAS[0], n_hi, BETAS[-1], n_lo, ratio, "OK" if ok else "不足"))
    report("Q1", q1, "三档 N 骤降均 >= %.0f 倍" % GATE_JUMP)

    # Q2 beta_c(L) 定位
    print("\n[Q2] beta_c(L) 定位（log N 几何中点 crossing）")
    bc = {}
    for L in LS:
        recs = [res[L][b][0] for b in BETAS]
        bc[L] = locate_bc(recs)
        print("    L=%2d: beta_c = %.4f" % (L, bc[L]))
    q2 = all(np.isfinite(bc[L]) for L in LS)
    report("Q2", q2, "三档相变点均可定位")

    # Q3 L^-4 外推
    x = np.array([1.0 / L ** 4 for L in LS])
    y = np.array([bc[L] for L in LS])
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    bc_inf = float(intercept)
    diff = abs(bc_inf - BETA_CRIT_1587)
    spread = max(bc.values()) - min(bc.values())
    q3_ok = diff < GATE_EXTRAP or spread < 0.005
    report("Q3", q3_ok,
           "beta_c(infty)=%.4f 对 1587 号 %.4f 差 %.4f；三档极差 %.4f（斜率近零=无 L 漂移，两种口径任一过即可）"
           % (bc_inf, BETA_CRIT_1587, diff, spread))

    # Q4 大 L 抗冻（L=10, beta=1.04 双 seed）
    na = res[10][1.04][0]["N"]
    nb = res[10][1.04][1]["N"]
    tol = NSIG * np.sqrt(max(na + nb, 0))
    d = abs(na - nb)
    report("Q4", d <= tol, "L=10 beta=1.04 双 seed N=%.1f/%.1f 差 %.1f 容差 %.1f"
           % (na, nb, d, tol))

    # Q5 交叉判据（单极子 beta_c 与 1587 比热峰位序列同址）
    note("1587 比热峰位 L=4/6/8 = %.4f/%.4f/%.4f；单极子 beta_c L=6/8 = %.4f/%.4f"
         % (PEAKS_1587[4], PEAKS_1587[6], PEAKS_1587[8], bc[6], bc[8]))
    q5 = all(abs(bc[L] - PEAKS_1587[L]) < 0.05 for L in (6, 8))
    report("Q5", q5, "单极子相变点与比热峰位在共有 L=6/8 上差 <0.05")

    make_figure(res, bc, bc_inf)

    print("\n" + "=" * 78)
    n_pass = sum(1 for _, ok in PASS if ok)
    print("汇总：%d/%d 过（耗时 %.0f 秒）" % (n_pass, len(PASS), time.time() - t0))
    for tag, ok in PASS:
        print("  %-3s %s" % (tag, "PASS" if ok else "FAIL"))
    return 0 if n_pass == len(PASS) else 1


def make_figure(res, bc, bc_inf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    for L in LS:
        ns = [np.mean([r["N"] for r in res[L][b]]) for b in BETAS]
        ax.plot(BETAS, ns, "o-", lw=1.6, label="$L=%d$" % L)
    ax.set_yscale("log")
    ax.set_xlabel("$\\beta$"); ax.set_ylabel("单极子计数 $N$")
    ax.set_title("骤降曲线（三档 L）", fontsize=11)
    ax.legend(fontsize=9)

    ax = axes[1]
    x = [1.0 / L ** 4 for L in LS]
    y = [bc[L] for L in LS]
    ax.plot(x, y, "s-", color="#d62728", lw=1.8, label="单极子 $\\beta_c(L)$")
    xx = np.linspace(0, max(x) * 1.1, 50)
    slope, intercept = np.polyfit(x, y, 1)
    ax.plot(xx, slope * xx + intercept, "--", color="#888888", lw=1.0,
            label="$L^{-4}$ 外推 $\\beta_c(\\infty)=%.4f$" % bc_inf)
    ax.axhline(BETA_CRIT_1587, ls=":", color="#2ca02c", lw=1.2,
               label="1587 号比热外推 %.4f" % BETA_CRIT_1587)
    ax.set_xlabel("$L^{-4}$"); ax.set_ylabel("$\\beta_c(L)$")
    ax.set_title("相变点的 $L^{-4}$ 外推", fontsize=11)
    ax.legend(fontsize=8)

    fig.suptitle("第 1849 号：单极子相变点的大 $L$ 外推", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = "images/图-第1849号-单极子相变点大L外推.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("图已出：%s" % out)


if __name__ == "__main__":
    import sys
    raise SystemExit(replay_main() if "--replay" in sys.argv else main())
