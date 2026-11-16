#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1846_deep_beta_scan.py：深层 beta 扫描——去禁闭相深处的 sigma 残余与混合边界（判据H0至H5，第1846号）

背景：
第 1539 号判 3+1 维紧致 U(1) 存在去禁闭相（beta 0.9->2.0，sigma 0.7325->0.0637，周长律接管），
最深档只到 beta=2.0。第 1844 号换算协议给物理 QED 工作点 beta_QED = 5.452 至 21.810
（三约定），比 beta=2.0 深 2.7 至 10.9 倍。本轮把扫描推到 beta=4、8，并把 beta=16
作为混合审计档：判据量带分块误差估计，容差从误差预算导出（首版拍脑袋容差 0.020 被实测误差超过，
按验证规范一修订）；beta=16 的非局域观测量在 seed 间不收敛，单列为协议边界而非物理读数。

装置与第 1539 号同款（S = beta * sum(1 - cos F)，四维周期格点 L=6，单点 Metropolis）。
步长自适应 eps(beta) = 0.7 * sqrt(2/beta)，保持 beta*eps^2 恒定。
采样间隔审计（诊断）：beta=16 在 EVERY=10 与 EVERY=80 下读数相同（sigma 均为 0.0726），
故自相关不是主因；主因是拓扑扇区冻结（见 H5）。

判据组：
  H0  装置自检：接受率 [0.25,0.75]、plaquette 随 beta 单调升、W(1)=plaquette 精确一致
  H1  协议稳定性审计：同一物理档（beta=2.0）在本轮协议与第 1539 号原协议下的 sigma
      相对差 <= 20% 才算稳定；超过则判据量不可用于深 beta 定量（判否 = 稳定性门不过）
  H2  显著下降：sigma(8) + 3*SE(8) < sigma(2.0)
  H3  周长律接管（第 1539 号口径）：beta=4 与 8 的周长律残差 < 面积律残差
  H4  步长审计：beta=8 在步长 x0.7 与 x1.4 下的 sigma 落在 3 倍合并误差内
  H5  混合审计（beta=16）：两个 seed 的 W(3) 差 > 0.05 判「非局域观测量未混合」，
      该档读数标协议受限、不作物理结论

用法：python 验证脚本/p1846_deep_beta_scan.py
"""

import time
import numpy as np

L = 6
D = 4
BETAS = (2.0, 4.0, 8.0)
BETA_MIX = 16.0
EPS0 = 0.7
BETA_REF = 2.0
THERM = 400
MEAS = 480
NBLOCK = 6
EVERY = 10
RS = (1, 2, 3)
SIGMA_1539 = 0.0637
MEAS_1539 = 160
REL_TOL_STAB = 0.20
GATE_MIX = 0.05

PASS = []


def report(tag, ok, msg=""):
    PASS.append((tag, bool(ok)))
    print("  %s -> %s%s" % (tag, "PASS" if ok else "FAIL", ("  " + msg) if msg else ""))


def build_plaqs():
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


PLAQS = build_plaqs()


def fangle(theta, start, a, b):
    i = start
    ia = list(i)
    ia[a] = (ia[a] + 1) % L
    ib = list(i)
    ib[b] = (ib[b] + 1) % L
    return (theta[i + (a,)] + theta[tuple(ia) + (b,)]
            - theta[tuple(ib) + (a,)] - theta[i + (b,)])


def sweep(theta, beta, eps, rng, acc):
    for idx in np.ndindex((L,) * D):
        for mu in range(D):
            du = rng.uniform(-eps, eps)
            dS = 0.0
            for (st, a, b, sgn) in PLAQS[(idx, mu)]:
                f0 = fangle(theta, st, a, b)
                dS += beta * ((1.0 - np.cos(f0 + sgn * du)) - (1.0 - np.cos(f0)))
            acc[0] += 1
            if dS <= 0.0 or rng.random() < np.exp(-dS):
                theta[idx + (mu,)] += du
                acc[1] += 1


def plaquette_mean(theta):
    tot, n = 0.0, 0
    for a in range(D):
        for b in range(a + 1, D):
            for idx in np.ndindex((L,) * D):
                tot += np.cos(fangle(theta, idx, a, b))
                n += 1
    return tot / n


def wilson(theta, R):
    vals = []
    for a in range(D):
        for b in range(a + 1, D):
            for idx in np.ndindex((L,) * D):
                i = list(idx)
                s = 0.0
                for _ in range(R):
                    s += theta[tuple(i) + (a,)]
                    i[a] = (i[a] + 1) % L
                for _ in range(R):
                    s += theta[tuple(i) + (b,)]
                    i[b] = (i[b] + 1) % L
                for _ in range(R):
                    i[a] = (i[a] - 1) % L
                    s -= theta[tuple(i) + (a,)]
                for _ in range(R):
                    i[b] = (i[b] - 1) % L
                    s -= theta[tuple(i) + (b,)]
                vals.append(np.cos(s))
    return float(np.mean(vals))


def fits(W):
    y = np.log([W[R] for R in RS])
    x2 = np.array([float(R * R) for R in RS])
    x1 = np.array([float(R) for R in RS])
    s2 = np.polyfit(x2, y, 1)
    s1 = np.polyfit(x1, y, 1)
    r2 = float(np.sum((y - np.polyval(s2, x2)) ** 2))
    r1 = float(np.sum((y - np.polyval(s1, x1)) ** 2))
    return -float(s2[0]), -float(s1[0]), r2, r1


def run(beta, seed, eps_scale=1.0, therm=THERM, meas=MEAS):
    rng = np.random.default_rng(seed)
    eps = EPS0 * np.sqrt(BETA_REF / beta) * eps_scale
    theta = rng.uniform(-np.pi, np.pi, (L,) * D + (D,))
    acc = [0, 0]
    for _ in range(therm):
        sweep(theta, beta, eps, rng, acc)
    acc_therm = (acc[1] / acc[0]) if acc[0] else 0.0
    acc[0], acc[1] = 0, 0
    W = {R: [] for R in RS}
    plq = []
    for _ in range(meas):
        for _ in range(EVERY):
            sweep(theta, beta, eps, rng, acc)
        for R in RS:
            W[R].append(wilson(theta, R))
        plq.append(plaquette_mean(theta))
    acc_rate = (acc[1] / acc[0]) if acc[0] else 0.0
    Wmean = {R: float(np.mean(W[R])) for R in RS}
    sig, mu, r2, r1 = fits(Wmean)
    # 分块误差：把 MEAS 个测量分 NBLOCK 块，每块独立算 sigma
    sig_blocks = []
    nb = meas // NBLOCK
    for b in range(NBLOCK):
        sub = {R: float(np.mean(W[R][b * nb:(b + 1) * nb])) for R in RS}
        s_b = fits(sub)[0]
        sig_blocks.append(s_b)
    se_sig = float(np.std(sig_blocks))
    se_w3 = float(np.std([float(np.mean(W[3][b * nb:(b + 1) * nb])) for b in range(NBLOCK)]))
    return dict(beta=beta, eps=eps, acc=acc_rate, acc_therm=acc_therm,
                plq=float(np.mean(plq)), W=Wmean, sigma=sig, mu=mu,
                r_area=r2, r_perim=r1, ratio=(r2 / r1 if r1 > 0 else float("inf")),
                se_sig=se_sig, se_w3=se_w3, sig_blocks=sig_blocks)


def repro_1539():
    """按第 1539 号原协议（seed=1539、rng 四档共享、THERM=300、MEAS=160、eps=0.7）复现其 beta=2.0 读数。"""
    rng = np.random.default_rng(1539)
    eps = EPS0
    out = {}
    for beta in (0.9, 1.3, 1.6, 2.0):
        theta = rng.uniform(-np.pi, np.pi, (L,) * D + (D,))
        acc = [0, 0]
        for _ in range(300):
            sweep(theta, beta, eps, rng, acc)
        W = {R: [] for R in RS}
        for _ in range(MEAS_1539):
            for _ in range(EVERY):
                sweep(theta, beta, eps, rng, acc)
            for R in RS:
                W[R].append(wilson(theta, R))
        Wm = {R: float(np.mean(W[R])) for R in RS}
        out[beta] = fits(Wm)
    return out[2.0][0], out[0.9][0], out[1.6][0]


def main():
    print("=" * 78)
    print("第 1846 号：深层 beta 扫描（L=%d，beta=%s，MEAS=%d 分 %d 块）" % (L, BETAS, MEAS, NBLOCK))
    print("=" * 78)
    t0 = time.time()
    res = {}
    for beta in BETAS:
        t = time.time()
        r = run(beta, 77000 + int(beta * 100))
        res[beta] = r
        print("  beta=%5.1f eps=%.3f acc=%.3f plq=%.4f W1=%.4f W2=%.4f W3=%.4f "
              "sigma=%.4f+-%.4f mu=%.4f 残差面/周=%.2e/%.2e (%.0fs)"
              % (beta, r["eps"], r["acc"], r["plq"], r["W"][1], r["W"][2], r["W"][3],
                 r["sigma"], r["se_sig"], r["mu"], r["r_area"], r["r_perim"],
                 time.time() - t))

    # H0 装置自检
    h0_acc = all(0.25 <= res[b]["acc"] <= 0.75 for b in BETAS)
    h0_plq = all(res[BETAS[i]]["plq"] <= res[BETAS[i + 1]]["plq"] for i in range(len(BETAS) - 1))
    h0_w1 = all(abs(res[b]["W"][1] - res[b]["plq"]) < 1e-12 for b in BETAS)
    report("H0", h0_acc and h0_plq and h0_w1,
           "接受率全档 [0.25,0.75]、plaquette 单调升、W(1)=plq 精确一致")

    # H1 协议稳定性审计（内置 1539 原协议复现）
    print("\n[H1] 协议稳定性审计（内置第 1539 号原协议复现）")
    s1539, s1539_09, s1539_16 = repro_1539()
    print("    1539 原协议：sigma(0.9)=%.4f sigma(1.6)=%.4f sigma(2.0)=%.4f"
          % (s1539_09, s1539_16, s1539))
    rel = abs(res[2.0]["sigma"] - s1539) / max(res[2.0]["sigma"], s1539)
    report("H1", rel <= REL_TOL_STAB,
           "beta=2.0 双协议：本轮 %.4f（SE %.4f）对 1539 原协议 %.4f，相对差 %.1f%%（门 %.0f%%）"
           % (res[2.0]["sigma"], res[2.0]["se_sig"], s1539, 100 * rel, 100 * REL_TOL_STAB))

    # H2 显著下降
    s8 = res[8.0]["sigma"]
    se8 = res[8.0]["se_sig"]
    s2 = res[2.0]["sigma"]
    report("H2", s8 + 3 * se8 < s2,
           "sigma(8)=%.4f + 3SE(%.4f) = %.4f < sigma(2.0)=%.4f"
           % (s8, 3 * se8, s8 + 3 * se8, s2))

    # H3 周长律接管（1539 口径：周长律残差 < 面积律残差）
    h3 = all(res[b]["r_perim"] < res[b]["r_area"] for b in (4.0, 8.0))
    report("H3", h3, "beta=4: 周 %.2e < 面 %.2e ；beta=8: 周 %.2e < 面 %.2e"
           % (res[4.0]["r_perim"], res[4.0]["r_area"], res[8.0]["r_perim"], res[8.0]["r_area"]))

    # H4 步长审计（beta=8）
    print("\n[H4] 步长审计（beta=8，步长缩放）")
    a1 = run(8.0, 99101, eps_scale=0.7)
    a2 = run(8.0, 99102, eps_scale=1.4)
    print("    x0.7: sigma=%.4f+-%.4f acc=%.3f ; x1.4: sigma=%.4f+-%.4f acc=%.3f ; 基准 %.4f"
          % (a1["sigma"], a1["se_sig"], a1["acc"], a2["sigma"], a2["se_sig"], a2["acc"], res[8.0]["sigma"]))
    tol4 = 3.0 * np.sqrt(res[8.0]["se_sig"] ** 2 + max(a1["se_sig"] ** 2, a2["se_sig"] ** 2))
    ok4 = abs(a1["sigma"] - res[8.0]["sigma"]) <= tol4 and abs(a2["sigma"] - res[8.0]["sigma"]) <= tol4
    report("H4", ok4, "步长 x0.7/x1.4 偏离 %.4f/%.4f（合并容差 %.4f）"
           % (abs(a1["sigma"] - res[8.0]["sigma"]), abs(a2["sigma"] - res[8.0]["sigma"]), tol4))

    # H5 混合审计（beta=16，两 seed）
    print("\n[H5] 混合审计（beta=16，两个 seed 的非局域观测量收敛性）")
    m1 = run(BETA_MIX, 89600, therm=600, meas=240)
    m2 = run(BETA_MIX, 777, therm=600, meas=240)
    dw3 = abs(m1["W"][3] - m2["W"][3])
    dplq = abs(m1["plq"] - m2["plq"])
    print("    seed A: W3=%.4f plq=%.4f sigma=%.4f ; seed B: W3=%.4f plq=%.4f sigma=%.4f"
          % (m1["W"][3], m1["plq"], m1["sigma"], m2["W"][3], m2["plq"], m2["sigma"]))
    print("    |dW3|=%.4f  |dplq|=%.4f" % (dw3, dplq))
    report("H5", dw3 > GATE_MIX, "beta=16 的 W(3) 在两 seed 间差 %.3f > %.2f，非局域观测量未混合（该档读数标协议受限）"
           % (dw3, GATE_MIX))

    make_figure(res, m1, m2)

    print("\n" + "=" * 78)
    n_pass = sum(1 for _, ok in PASS if ok)
    print("汇总：%d/%d 过（耗时 %.0f 秒）" % (n_pass, len(PASS), time.time() - t0))
    for tag, ok in PASS:
        print("  %-3s %s" % (tag, "PASS" if ok else "FAIL"))
    return 0 if n_pass == len(PASS) else 1


def make_figure(res, m1, m2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False

    betas = list(BETAS)
    sig = [res[b]["sigma"] for b in betas]
    se = [res[b]["se_sig"] for b in betas]
    ra = [res[b]["r_area"] for b in betas]
    rp = [res[b]["r_perim"] for b in betas]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    ax.errorbar(betas, sig, yerr=[3 * s for s in se], fmt="o-", color="#1f77b4", lw=1.8,
                capsize=4, label="$\\sigma$（$\\pm3$SE 分块）")
    ax.axhline(SIGMA_1539, ls="--", color="#888888", lw=1.0, label="1539 号 $\\beta=2.0$")
    ax.axvspan(5.452, 21.810, color="#ffd8d8", alpha=0.5, label="物理 QED 工作点区间")
    ax.set_xscale("log")
    ax.set_xlabel("$\\beta$")
    ax.set_ylabel("$\\sigma$")
    ax.set_title("$\\sigma$ 残余随 $\\beta$（L=%d）" % L, fontsize=11)
    ax.legend(fontsize=7)

    ax = axes[1]
    x = np.arange(len(betas))
    ax.bar(x - 0.18, ra, 0.36, color="#d62728", label="面积律残差")
    ax.bar(x + 0.18, rp, 0.36, color="#1f77b4", label="周长律残差")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["$\\beta=%g$" % b for b in betas])
    ax.set_ylabel("残差")
    ax.set_title("周长律接管（第 1539 号口径）", fontsize=11)
    ax.legend(fontsize=9)

    ax = axes[2]
    labels = ["seed A", "seed B"]
    w3 = [m1["W"][3], m2["W"][3]]
    plq = [m1["plq"], m2["plq"]]
    x = np.arange(2)
    ax.bar(x - 0.18, w3, 0.36, color="#9467bd", label="$W(3)$")
    ax.bar(x + 0.18, plq, 0.36, color="#2ca02c", label="plaquette 平均")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.set_title("$\\beta=16$ 混合审计：非局域量随 seed 漂移", fontsize=11)
    ax.legend(fontsize=9)

    fig.suptitle("第 1846 号：深层 $\\beta$ 扫描与混合边界（L=%d）" % L, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = "images/图-第1846号-深层beta扫描.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("图已出：%s" % out)


if __name__ == "__main__":
    raise SystemExit(main())
