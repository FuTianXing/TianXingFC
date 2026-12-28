# -*- coding: utf-8 -*-
r"""
p2210_3d_end_to_end.py

[第2210号 P3-12三维端到端整链] 从三维真实演化初态到装置输出的整链读数

承接第 2003 号（一维端到端，5/5）与第 2002 号（三维真实动力学，4/4）。
第 2002 号只做三维分环节，第 2003 号端到端整链仅一维；本轮把端到端整链
移植到三维可分离束缚格点：三维随机叠加初态演化 → 泊松事件流按 |psi(t)|^2
选站 → 探测效率 eta=0.5 → 逐站非瘫痪死时间 tau_d → 反解修正 → 与 rho_lim 比较。

模型：三维 L=12（L^3=1728）、K_xyz=[0.15,0.19,0.23]、八个本征态 n in {0,1}^3
随机叠加（权重与相位沿用第 2002 号种子 20261205，rho_lim 与第 2002 号同）；
事件流用独立种子 20261229；泊松流率 1/tau（tau=2*pi/(E_1-E_0)），每事件按
|psi_j(t)|^2 选站；效率 eta=0.5；逐站非瘫痪死时间 tau_d in {80*tau, 96*tau}
（三维 rho_max=0.011368，有效压缩 x_max=eta*rho_max*tau_d/tau 为 0.455/0.546，
与一维第 2003 号 4*tau/8*tau 的 x_max 区间相近；三维同一 tau_d 倍数的 x 比
一维小约 13 倍，故按有效压缩匹配）；反解 lambda_j = lambda_j^obs/(1-lambda_j^obs*tau_d)。
目标为 rho_lim，构造剖面 rho_const 为三维基态模方（Delta=0.383348，与第 2002 号同）。

判据（先立，再实现）
--------------------
J7a 三维无装置端到端：tau_d=0，计数占比对 rho_lim 的 TVD 随 n 按 n^-1/2
    （斜率 -0.5+/-0.2），末档 <0.02（三维支撑 1662 站、理论噪声约 0.0133）。
J7b 三维有装置端到端：tau_d in {80*tau, 96*tau}，未修正 TVD 停平台（末两档比
    <1.5、末档 >3 倍未修正理论噪声）；反解修正后按 n^-1/2（斜率 -0.5+/-0.2）、
    末档 <0.035（三维修正噪声预算：80*tau 约 0.018、96*tau 约 0.020）。
J7c 误差可加性：修正后末档 TVD 与同 n 修正理论噪声
    sigma_corr = 1/sqrt(2*pi*n)*sum sqrt(p(1-p))/(1-p*tau_d)^2 的比在 0.7 至 1.6
    （装置残差不超过修正后统计噪声）。
J7d 恒真对照：把目标换成构造剖面 rho_const，修正后端到端 TVD 收敛到剖面距离
    Delta（差 <0.02、Delta >0.1），判据量对目标敏感。
J7e 跨轮前提：三维八能量两两最小间隔 >1e-6（实测 0.0560）；rho_lim 与
    第 2002 号的距离 Delta 复现 0.383348（差 <1e-6）。
J7f 维度无关结构：三维的收敛斜率、未修正平台、修正后残差/噪声比与第 2003 号
    一维结构一致（斜率 -0.5+/-0.2、残差/噪声 0.7 至 1.6、平台 >3 倍噪声），
    数值随维数变（三维支撑与噪声基线大于一维）。

确定性种子：模型 20261205，事件流 20261229。图存 images/p2210_3d_end_to_end.png。
"""
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

L = 12
JC = L // 2
KAPPA = 1.0
KXYZ = [0.15, 0.19, 0.23]
M = 8
SEED_MODEL = 20261205
SEED = 20261229
NS = np.array([10000, 25000, 62500, 156250, 390625])
REPS = 3
BATCH = 1000
ETA = 0.5
TAU_D_FACTORS = [80.0, 96.0]
REF_DELTA = 0.383348
REF_1D_SLOPE = -0.5916
REF_1D_RATIOS = [1.11, 1.25]


def build_H1(K):
    j = np.arange(L)
    d = j - JC
    d = np.where(d > L / 2, d - L, d)
    V = 0.5 * K * d ** 2
    H = np.diag(V + 2.0 * KAPPA)
    H += np.diag(-KAPPA * np.ones(L - 1), 1) + np.diag(-KAPPA * np.ones(L - 1), -1)
    H[0, L - 1] = -KAPPA
    H[L - 1, 0] = -KAPPA
    return H


def tv(freq, target):
    return 0.5 * np.abs(freq - target).sum()


def slope(xs, ys):
    return float(np.polyfit(np.log(np.asarray(xs, float)), np.log(np.asarray(ys, float)), 1)[0])


def theory_tvd(p, n):
    return float(np.sum(np.sqrt(p * (1.0 - p))) / np.sqrt(2.0 * np.pi * n))


def theory_tvd_corr(p, n, tau_d, tau, eta=ETA):
    f = tau_d / tau
    q = p / (1.0 + eta * p * f)
    q = q / q.sum()
    amp = 1.0 / (1.0 - eta * q * f) ** 2
    return float(np.sum(np.sqrt(p * (1.0 - p)) * amp) / np.sqrt(2.0 * np.pi * n))


def per_site_deadtime(times, sites, det_mask, tau_d, nsite):
    keep = np.zeros(len(times), dtype=bool)
    t_last = np.full(nsite, -np.inf)
    for i in range(len(times)):
        j = sites[i]
        if det_mask[i] and times[i] - t_last[j] > tau_d:
            keep[i] = True
            t_last[j] = times[i]
    return keep


def invert_deadtime(n, t_obs, tau_d):
    lam_obs = n / t_obs
    denom = np.clip(1.0 - lam_obs * tau_d, 1e-3, None)
    lam_true = lam_obs / denom
    return lam_true / lam_true.sum()


def main():
    t0 = time.time()
    rng_model = np.random.default_rng(SEED_MODEL)
    rng = np.random.default_rng(SEED)
    Hx = build_H1(KXYZ[0])
    Hy = build_H1(KXYZ[1])
    Hz = build_H1(KXYZ[2])
    Ex, Px = np.linalg.eigh(Hx)
    Ey, Py = np.linalg.eigh(Hy)
    Ez, Pz = np.linalg.eigh(Hz)
    nvecs = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    idx = np.arange(L ** 3)
    ii, jj, kk = np.unravel_index(idx, (L, L, L))
    Psi = np.zeros((L ** 3, M), dtype=complex)
    for m, (a, b, c) in enumerate(nvecs):
        Psi[:, m] = Px[ii, a] * Py[jj, b] * Pz[kk, c]
    Ev = np.array([Ex[a] + Ey[b] + Ez[c] for a, b, c in nvecs])
    w = rng_model.dirichlet(np.ones(M))
    c = np.sqrt(w) * np.exp(1j * rng_model.uniform(0, 2 * np.pi, M))
    rho_lim = (np.abs(Psi) ** 2) @ (np.abs(c) ** 2)
    rho_lim /= rho_lim.sum()
    rho_const = np.abs(Psi[:, 0]) ** 2
    rho_const /= rho_const.sum()
    dist = tv(rho_lim, rho_const)
    mask = rho_lim > 1e-10
    Lsub = int(mask.sum())
    rho_sub = rho_lim[mask] / rho_lim[mask].sum()
    rho_const_sub = rho_const[mask] / rho_const[mask].sum()
    Psi_sub = Psi[mask, :]
    tau = 2.0 * np.pi / (Ev[1] - Ev[0])
    sigma0 = theory_tvd(rho_sub, NS[-1])
    print("=" * 78)
    print("第2210号 P3-12三维端到端：三维演化初态 → 计数 → 装置 → 修正 → 份额")
    print("=" * 78)
    print(f"L={L}, L^3={L**3}, 支撑={Lsub}, rho_max={rho_sub.max():.6f}, tau={tau:.4f}")
    print(f"Delta(rho_lim, rho_const)={dist:.6f} (第2002号参考 {REF_DELTA})")
    print(f"末档未修正理论噪声 sigma0={sigma0:.6f}, 80*tau 修正噪声={theory_tvd_corr(rho_sub, NS[-1], 80*tau, tau):.6f}, "
          f"96*tau 修正噪声={theory_tvd_corr(rho_sub, NS[-1], 96*tau, tau):.6f}")

    def source_sites(n):
        times = np.cumsum(rng.exponential(tau, size=n))
        sites = np.zeros(n, dtype=int)
        for s in range(0, n, BATCH):
            t = times[s:s + BATCH]
            ph = np.exp(-1j * np.outer(t, Ev)) * c[None, :]
            psi = Psi_sub @ ph.T
            p = np.abs(psi) ** 2
            p /= p.sum(axis=0, keepdims=True)
            cum = np.cumsum(p, axis=0)
            u = rng.random(len(t))
            sites[s:s + BATCH] = (cum < u[None, :]).sum(axis=0)
        return times, sites

    results = {}
    for n in NS:
        acc = {"td0": []}
        for f in TAU_D_FACTORS:
            acc[f"raw{f}"] = []
            acc[f"cor{f}"] = []
            acc[f"corB{f}"] = []
        for _ in range(REPS):
            times, sites = source_sites(n)
            det = rng.random(n) < ETA
            t_obs = float(times[-1])
            keep0 = per_site_deadtime(times, sites, det, 0.0, Lsub)
            n0 = np.bincount(sites[keep0], minlength=Lsub).astype(float)
            acc["td0"].append(tv(n0 / n0.sum(), rho_sub))
            for f in TAU_D_FACTORS:
                td = f * tau
                keep = per_site_deadtime(times, sites, det, td, Lsub)
                nk = np.bincount(sites[keep], minlength=Lsub).astype(float)
                acc[f"raw{f}"].append(tv(nk / nk.sum(), rho_sub))
                p_cor = invert_deadtime(nk, t_obs, td)
                acc[f"cor{f}"].append(tv(p_cor, rho_sub))
                acc[f"corB{f}"].append(tv(p_cor, rho_const_sub))
        row = {k: float(np.mean(v)) for k, v in acc.items()}
        results[n] = row
        print(f"n={n:>7d}  td0 {row['td0']:.6f} | " +
              " | ".join(f"td={f:.0f}tau raw {row[f'raw{f}']:.6f} cor {row[f'cor{f}']:.6f} "
                         f"corB {row[f'corB{f}']:.6f}" for f in TAU_D_FACTORS))

    print("-" * 78)
    td0_list = [results[n]["td0"] for n in NS]
    s_a = slope(NS, td0_list)
    print(f"J7a 斜率={s_a:.4f} (-0.5+/-0.2), 末档={td0_list[-1]:.6f} (<0.02), 首末比={td0_list[0]/td0_list[-1]:.2f}")
    J7a = (abs(s_a + 0.5) <= 0.2) and (td0_list[-1] < 0.02)

    j7b_ok, j7c_ok, j7d_ok = True, True, True
    ratios = []
    for f in TAU_D_FACTORS:
        td = f * tau
        raw = [results[n][f"raw{f}"] for n in NS]
        cor = [results[n][f"cor{f}"] for n in NS]
        cb = [results[n][f"corB{f}"] for n in NS]
        s_raw = slope(NS, raw)
        s_cor = slope(NS, cor)
        ratio = cor[-1] / theory_tvd_corr(rho_sub, NS[-1], td, tau)
        ratios.append(ratio)
        print(f"J7b td={f:.0f}tau: raw 末档={raw[-1]:.6f} 末两档比={raw[-1]/raw[-2]:.3f} (<1.5) "
              f"末档/噪声={raw[-1]/sigma0:.2f} (>3) 斜率={s_raw:.4f}; cor 斜率={s_cor:.4f} (-0.5+/-0.2) "
              f"末档={cor[-1]:.6f} (<0.035)")
        print(f"J7c td={f:.0f}tau: 末档/修正理论噪声={ratio:.4f} (0.7 至 1.6)")
        print(f"J7d td={f:.0f}tau: 对构造剖面末档={cb[-1]:.6f} vs Delta={dist:.6f} (差 {abs(cb[-1]-dist):.6f})")
        j7b_ok = j7b_ok and (raw[-1] / raw[-2] < 1.5) and (raw[-1] > 3.0 * sigma0) and \
                 (abs(s_cor + 0.5) <= 0.2) and (cor[-1] < 0.035)
        j7c_ok = j7c_ok and (0.7 <= ratio <= 1.6)
        j7d_ok = j7d_ok and (abs(cb[-1] - dist) < 0.02) and (dist > 0.1)

    gaps = np.abs(Ev[:, None] - Ev[None, :])
    mind = float(gaps[gaps > 1e-12].min())
    delta_ok = abs(dist - REF_DELTA) < 1e-6
    print(f"J7e 八能量最小间隔={mind:.4e} (>1e-6), Delta复现={dist:.6f} 差={abs(dist-REF_DELTA):.2e} (<1e-6)")
    J7e = (mind > 1e-6) and delta_ok

    struct_ok = (abs(s_a + 0.5) <= 0.2) and all(0.7 <= r <= 1.6 for r in ratios) and \
                all(results[NS[-1]][f"raw{f}"] > 3.0 * sigma0 for f in TAU_D_FACTORS)
    print(f"J7f 维度无关结构：三维斜率={s_a:.3f}（1D 参考 {REF_1D_SLOPE}），"
          f"修正/噪声={ratios}（1D 参考 {REF_1D_RATIOS}），结构一致={struct_ok}")
    J7f = struct_ok

    verdict = [("J7a", J7a), ("J7b", j7b_ok), ("J7c", j7c_ok), ("J7d", j7d_ok),
               ("J7e", J7e), ("J7f", J7f)]
    print("=" * 78)
    print("判据：" + "  ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in verdict))
    print(f"合计 {sum(v for _, v in verdict)}/{len(verdict)}")

    # ---------------- 图 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2))
    ax = axes[0, 0]
    ax.loglog(NS, td0_list, "o-", label="三维无装置")
    ax.loglog(NS, td0_list[0] * np.sqrt(NS[0] / NS), "k--", alpha=0.5, label="n^{-1/2} 参考")
    ax.set_xlabel("样本数 n")
    ax.set_ylabel("TVD（vs 份额）")
    ax.set_title("J7a 三维无装置端到端")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for f in TAU_D_FACTORS:
        ax.loglog(NS, [results[n][f"raw{f}"] for n in NS], "s--", alpha=0.7, label=f"td={f:.0f}tau 未修正")
        ax.loglog(NS, [results[n][f"cor{f}"] for n in NS], "o-", label=f"td={f:.0f}tau 修正后")
    ax.loglog(NS, td0_list, "k:", alpha=0.6, label="无死时间")
    ax.set_xlabel("样本数 n")
    ax.set_ylabel("TVD（vs 份额）")
    ax.set_title("J7b 三维有装置端到端与可逆修正")
    ax.legend(fontsize=7)

    ax = axes[1, 0]
    labels = [f"td={f:.0f}tau" for f in TAU_D_FACTORS]
    raw_l = [results[NS[-1]][f"raw{f}"] for f in TAU_D_FACTORS]
    cor_l = [results[NS[-1]][f"cor{f}"] for f in TAU_D_FACTORS]
    x = np.arange(len(labels))
    ax.bar(x - 0.18, raw_l, 0.36, label="未修正", color="C1", alpha=0.8)
    ax.bar(x + 0.18, cor_l, 0.36, label="修正后", color="C0", alpha=0.8)
    ax.axhline(sigma0, color="gray", ls=":", label="未修正理论噪声")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("末档 TVD")
    ax.set_title("J7c 装置残差被压到修正噪声内")
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    devs = []
    for f in TAU_D_FACTORS:
        dev = [abs(results[n][f"corB{f}"] - dist) for n in NS]
        devs.append(dev)
        ax.loglog(NS, dev, "o-", label=f"td={f:.0f}tau 修正后→构造剖面")
    ax.loglog(NS, devs[0][0] * np.sqrt(NS[0] / NS), "k--", alpha=0.5, label="n^{-1/2} 参考")
    ax.set_xlabel("样本数 n")
    ax.set_ylabel("|TVD - Delta|")
    ax.set_title("J7d 恒真对照：按 n^{-1/2} 收敛到剖面距离")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig("images/p2210_3d_end_to_end.png", dpi=140)
    print(f"图已存 images/p2210_3d_end_to_end.png，用时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
