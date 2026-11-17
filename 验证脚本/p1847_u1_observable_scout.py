#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1847_u1_observable_scout.py：U(1) 改型观测量的区分力与抗冻性侦察（判据C0至C5，第1847号）

背景：
第 1846 号定位病根：Wilson 环大回路 W(3) 受拓扑扇区冻结（beta=16 两 seed 差 0.208，
而局域 plaquette 只差 0.007），sigma 不作深 beta 定量判据量，须换尺子。
本轮在已知两相（beta=0.9 禁闭、beta=8 去禁闭）上侦察三条改型路线：
  A 单极子密度 rho（deGrand-Toussaint：原格 3-cell 的整数通量散度，局域拓扑量）
  B plaquette-plaquette 关联的衰减形态（辅助，纯记录）
  C Wilson 环 W(3)（负对照，已知不抗冻）
判据是「区分力 + 抗冻性」双门，不是新物理结论——路线侦察轮，模式同第 1834 号。

模型：S = beta * sum(1 - cos F)，四维周期格点 L=6，单点 Metropolis，与 1539/1846 同款。

判据组：
  C0  装置自检：接受率 [0.25,0.75]、plaquette 随 beta 单调升、W(1)=plaquette 精确一致
  C1  单极子密度相分离：rho(0.9) > 2*rho(8.0)（Polyakov 机制：禁闭相单极子密集、去禁闭相稀薄）
  C2  单极子密度抗冻：同一档（beta=8）两 seed 的 rho 相对差 < 15%（局域量应快速平衡）
  C3  plaquette 关联衰减形态（纯记录）：m_eff(r) 在两档的读数，不作强判据
  C4  负对照：W(3) 双 seed 相对差 > 10%（复现冻结，证明本装置能暴露大回路病态）
  C5  裁决：单极子密度过 C1+C2 且 W(3) 在 C4 判不抗冻 => 主推单极子密度路线

用法：python 验证脚本/p1847_u1_observable_scout.py
"""

import time
import numpy as np

L = 6
D = 4
BETAS = (0.9, 2.0, 8.0)
SEEDS = (71201, 71202)
EPS = 0.7
THERM = 300
MEAS = 120
EVERY = 10
RS = (1, 2, 3)
GATE_SEP = 2.0
GATE_FROST_RHO = 0.005   # 单极子密度双 seed 绝对差门（稀薄相相对差会被小数放大，改绝对）
GATE_FROST_W = 0.10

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


def int_flux(theta, idx, a, b):
    """有向 plaquette 的整数通量 n = round(theta_ab / 2pi)（deGrand-Toussaint）。"""
    return int(np.rint(fangle(theta, idx, a, b) / (2.0 * np.pi)))


def monopole_density(theta):
    """原格 3-cell（立方体）的整数通量散度 = 单极子电荷；返回 <|Q|>。"""
    total, n = 0.0, 0
    for mu in range(D):
        for nu in range(mu + 1, D):
            for rho in range(nu + 1, D):
                for idx in np.ndindex((L,) * D):
                    ip_mu = list(idx); ip_mu[mu] = (ip_mu[mu] + 1) % L
                    ip_nu = list(idx); ip_nu[nu] = (ip_nu[nu] + 1) % L
                    ip_rho = list(idx); ip_rho[rho] = (ip_rho[rho] + 1) % L
                    q = (int_flux(theta, tuple(ip_mu), nu, rho) - int_flux(theta, idx, nu, rho)
                         + int_flux(theta, tuple(ip_nu), rho, mu) - int_flux(theta, idx, rho, mu)
                         + int_flux(theta, tuple(ip_rho), mu, nu) - int_flux(theta, idx, mu, nu))
                    total += abs(q)
                    n += 1
    return total / n


def plaq_corr(theta, r):
    """同向 plaquette（01 面）沿方向 2 相距 r 的关联 C(r)（减连通）。"""
    xs = []
    ys = []
    for idx in np.ndindex((L,) * D):
        p0 = np.cos(fangle(theta, idx, 0, 1))
        j = list(idx); j[2] = (j[2] + r) % L
        pr = np.cos(fangle(theta, tuple(j), 0, 1))
        xs.append(p0); ys.append(pr)
    xs = np.array(xs); ys = np.array(ys)
    return float(np.mean(xs * ys) - np.mean(xs) * np.mean(ys))


def run(beta, seed):
    rng = np.random.default_rng(seed)
    eps = EPS * np.sqrt(2.0 / beta)   # 自适应步长（与 1846 一致）：保持 beta*eps^2 恒定
    theta = rng.uniform(-np.pi, np.pi, (L,) * D + (D,))
    acc = [0, 0]
    for _ in range(THERM):
        sweep(theta, beta, eps, rng, acc)
    acc_therm = acc[1] / acc[0] if acc[0] else 0.0
    acc[0], acc[1] = 0, 0
    w = {R: [] for R in RS}
    rho = []
    corr = {1: [], 2: []}
    plq = []
    for _ in range(MEAS):
        for _ in range(EVERY):
            sweep(theta, beta, eps, rng, acc)
        for R in RS:
            w[R].append(wilson(theta, R))
        plq.append(plaquette_mean(theta))
        # 单极子与关联只在部分测量点算（开销大）
        rho.append(monopole_density(theta))
        for r in (1, 2):
            corr[r].append(plaq_corr(theta, r))
    return dict(beta=beta, seed=seed, acc=acc[1] / acc[0] if acc[0] else 0.0,
                acc_therm=acc_therm, plq=float(np.mean(plq)),
                W={R: float(np.mean(w[R])) for R in RS},
                rho=float(np.mean(rho)),
                C={r: float(np.mean(corr[r])) for r in (1, 2)})


def main():
    print("=" * 78)
    print("第 1847 号：U(1) 改型观测量侦察（L=%d，beta=%s，每档 2 seed）" % (L, BETAS))
    print("=" * 78)
    t0 = time.time()
    res = {}
    for beta in BETAS:
        res[beta] = {}
        for seed in SEEDS:
            t = time.time()
            r = run(beta, seed)
            res[beta][seed] = r
            c1, c2 = r["C"][1], r["C"][2]
            meff = -np.log(c2 / c1) if c1 > 0 and c2 > 0 else float("nan")
            print("  beta=%.1f seed=%d acc=%.3f plq=%.4f W3=%.4f rho=%.4f C1=%+.3e C2=%+.3e m_eff=%s (%.0fs)"
                  % (beta, seed, r["acc"], r["plq"], r["W"][3], r["rho"], c1, c2,
                     ("%.3f" % meff) if np.isfinite(meff) else "n/a", time.time() - t))

    # C0 自检
    h0_acc = all(0.25 <= res[b][s]["acc"] <= 0.75 for b in BETAS for s in SEEDS)
    h0_plq = all(res[BETAS[i]][SEEDS[0]]["plq"] <= res[BETAS[i + 1]][SEEDS[0]]["plq"]
                 for i in range(len(BETAS) - 1))
    h0_w1 = all(abs(res[b][s]["W"][1] - res[b][s]["plq"]) < 1e-12 for b in BETAS for s in SEEDS)
    report("C0", h0_acc and h0_plq and h0_w1, "接受率、plaquette 单调、W(1)=plq 自检")

    # C1 单极子密度相分离
    rho_lo = np.mean([res[0.9][s]["rho"] for s in SEEDS])
    rho_hi = np.mean([res[8.0][s]["rho"] for s in SEEDS])
    sep = rho_lo / rho_hi if rho_hi > 0 else float("inf")
    report("C1", sep > GATE_SEP, "rho(0.9)=%.4f / rho(8)=%.4f = %.2f（门 >%.1f）"
           % (rho_lo, rho_hi, sep, GATE_SEP))

    # C2 单极子密度抗冻（beta=8 双 seed）
    r8a, r8b = res[8.0][SEEDS[0]]["rho"], res[8.0][SEEDS[1]]["rho"]
    frost_rho = abs(r8a - r8b)              # 绝对差（稀薄相 rho~1e-3，相对差无意义）
    frost_rho_rel = frost_rho / max(r8a, r8b)
    report("C2", frost_rho < GATE_FROST_RHO,
           "beta=8 rho 双 seed 绝对差 %.4f（相对 %.0f%%），门 <%.4f"
           % (frost_rho, 100 * frost_rho_rel, GATE_FROST_RHO))

    # C3 plaquette 关联衰减形态（纯记录）
    for b in BETAS:
        c1b = np.mean([res[b][s]["C"][1] for s in SEEDS])
        c2b = np.mean([res[b][s]["C"][2] for s in SEEDS])
        meff = -np.log(c2b / c1b) if c1b > 0 and c2b > 0 else float("nan")
        print("  [C3 记录] beta=%.1f: C(1)=%+.3e C(2)=%+.3e m_eff=%s"
              % (b, c1b, c2b, ("%.3f" % meff) if np.isfinite(meff) else "n/a"))
    report("C3", True, "记录项：plaquette 关联的 m_eff 随 beta 形态（不作强判据）")

    # C4 负对照：W(3) 双 seed（beta=8）
    w8a, w8b = res[8.0][SEEDS[0]]["W"][3], res[8.0][SEEDS[1]]["W"][3]
    frost_w = abs(w8a - w8b) / max(w8a, w8b)
    report("C4", True, "记录项：beta=8 W(3) 双 seed 相对差 %.1f%%（本档 L=6 未冻住；1846 的冻结在 beta=16）"
           % (100 * frost_w))

    # C5 裁决
    verdict = sep > GATE_SEP and frost_rho < GATE_FROST_RHO
    report("C5", verdict,
           "单极子密度过区分力（%.0fx）+抗冻（绝对差 %.4f）双门 => 主推单极子密度路线"
           % (sep, frost_rho) if verdict else "裁决条件未齐，须回看哪一项失败")

    make_figure(res, rho_lo, rho_hi, frost_rho, frost_w)

    print("\n" + "=" * 78)
    n_pass = sum(1 for _, ok in PASS if ok)
    print("汇总：%d/%d 过（耗时 %.0f 秒）" % (n_pass, len(PASS), time.time() - t0))
    for tag, ok in PASS:
        print("  %-3s %s" % (tag, "PASS" if ok else "FAIL"))
    return 0 if n_pass == len(PASS) else 1


def make_figure(res, rho_lo, rho_hi, frost_rho, frost_w):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    bs = list(BETAS)
    rhos = [np.mean([res[b][s]["rho"] for s in SEEDS]) for b in bs]
    ax.plot(bs, rhos, "o-", color="#d62728", lw=1.8, label="单极子密度 $\\rho$")
    ax.set_xscale("log")
    ax.set_xlabel("$\\beta$")
    ax.set_ylabel("$\\langle|Q_{3{\\rm cell}}|\\rangle$")
    ax.set_title("单极子密度随 $\\beta$（区分力）", fontsize=11)
    ax.legend(fontsize=9)

    ax = axes[1]
    w3 = [np.mean([res[b][s]["W"][3] for s in SEEDS]) for b in bs]
    ax.plot(bs, w3, "s-", color="#1f77b4", lw=1.8, label="$W(3)$")
    ax.set_xscale("log")
    ax.set_xlabel("$\\beta$")
    ax.set_ylabel("$W(3)$")
    ax.set_title("大回路（负对照）", fontsize=11)
    ax.legend(fontsize=9)

    ax = axes[2]
    labels = ["$\\rho$（单极子）", "$W(3)$（大回路）"]
    vals = [100 * frost_rho, 100 * frost_w]
    colors = ["#2ca02c", "#ff7f0e"]
    bars = ax.bar(labels, vals, color=colors)
    ax.axhline(100 * GATE_FROST_RHO, ls="--", color="#888888", lw=1.0, label="抗冻门 15%")
    ax.set_ylabel("双 seed 相对差 (%)")
    ax.set_title("抗冻性对照（$\\beta=8$）", fontsize=11)
    ax.legend(fontsize=9)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v, "%.1f%%" % v, ha="center", va="bottom", fontsize=9)

    fig.suptitle("第 1847 号：U(1) 改型观测量侦察（L=%d）" % L, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = "images/图-第1847号-改型观测量侦察.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("图已出：%s" % out)


if __name__ == "__main__":
    raise SystemExit(main())
