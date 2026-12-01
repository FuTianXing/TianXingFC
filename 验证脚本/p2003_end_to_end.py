# -*- coding: utf-8 -*-
r"""
p2003_end_to_end.py

[第2003号 P3-12攻坚·端到端] 从演化初态到装置输出的整链读数

数学审查发现的结构性缺口：第 1998 至 2002 号是分环节闭合（演化→时间平均、
时间平均→系综份额、装置→份额、触发时刻、三维），但「计数频率 = 份额」的
端到端链条没有单独判据；传递性只给误差上界，不给读数。本轮把演化、计数、
装置与修正串成一条链，直接测端到端偏差。

模型：一维束缚格点 L=256、K=0.01、六模随机叠加；泊松事件流（率 1/tau，
每摆程一次），每事件按 |psi_j(t)|^2 选站；探测效率 eta=0.5；逐站非瘫痪死时间
tau_d in {0, 2*tau, 4*tau}；修正取 lambda_j = lambda_j^obs/(1-lambda_j^obs tau_d)
（要求 lambda_j^obs tau_d < 1，实测最大约 0.8）。目标为 rho_lim。

判据（先立，再实现）
--------------------
J7a 无装置端到端：tau_d=0，计数占比对 rho_lim 的 TVD 随 n 按 n^-1/2
    （斜率 -0.5+/-0.2），末档 <0.02（把第 1998 号的演化计数换成泊松流复验）。
J7b 有装置端到端：tau_d in {4*tau,8*tau}（rho_max*tau_d=0.4 与 0.8，反解稳定），
    未修正 TVD 停平台（末两档比 <1.5、末档 >3 倍理论统计噪声；不用斜率作判据，
    小 n 区由统计噪声主导），反解修正后按 n^-1/2（斜率 -0.5+/-0.2）、末档 <0.02。
J7c 误差可加性：修正后端到端末档 TVD 与同 n 理论统计噪声
    1/sqrt(2 pi n)*sum sqrt(p(1-p)) 的比在 0.7 至 1.6（装置残差不超过统计噪声）。
J7d 恒真对照：把目标换成构造剖面 rho_const，修正后端到端 TVD 收敛到剖面距离
    （差 <0.02、距离 >0.1），判据量对目标敏感。
J7e 跨轮前提：第 2002 号各向异性模型的八个能量两两最小间隔 >1e-6
    （非简并前提的显式断言；该号判据未单列此项）。

确定性种子 20261206。图存 images/p2003_end_to_end.png。
"""
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

L = 256
JC = L // 2
KAPPA = 1.0
K = 0.01
M = 6
SEED = 20261206
NS = np.array([10000, 25000, 62500, 156250, 390625])
BATCH = 1000
ETA = 0.5
TAU_D_FACTORS = [4.0, 8.0]


def build_H(K):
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


def per_site_deadtime(times, sites, det_mask, tau_d):
    keep = np.zeros(len(times), dtype=bool)
    t_last = np.full(L, -np.inf)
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
    rng = np.random.default_rng(SEED)
    H = build_H(K)
    E, Phi = np.linalg.eigh(H)
    modes = np.arange(M)
    w = rng.dirichlet(np.ones(M))
    c = np.sqrt(np.abs(w)) * np.exp(1j * rng.uniform(0, 2 * np.pi, M))
    rho_lim = (np.abs(Phi[:, modes]) ** 2) @ (np.abs(c) ** 2)
    rho_lim /= rho_lim.sum()
    rho_const = Phi[:, 0] ** 2
    rho_const /= rho_const.sum()
    dist = tv(rho_lim, rho_const)
    tau = 2.0 * np.pi / (E[1] - E[0])
    print("=" * 76)
    print("第2003号 P3-12 端到端：演化初态 → 计数 → 装置 → 修正 → 份额")
    print("=" * 76)
    print(f"tau = {tau:.4f}, eta = {ETA}, rho_lim 归一化误差 = {abs(rho_lim.sum()-1):.2e}, Delta = {dist:.6f}")

    def source_sites(n, mean_dt):
        """泊松事件流 + 每事件按 |psi_j(t)|^2 选站。"""
        times = np.cumsum(rng.exponential(mean_dt, size=n))
        sites = np.zeros(n, dtype=int)
        PhiM = Phi[:, modes]
        EM = E[modes]
        for s in range(0, n, BATCH):
            t = times[s:s + BATCH]
            ph = np.exp(-1j * np.outer(t, EM)) * c[None, :]
            psi = PhiM @ ph.T
            p = np.abs(psi) ** 2
            p /= p.sum(axis=0, keepdims=True)
            cum = np.cumsum(p, axis=0)
            u = rng.random(len(t))
            sites[s:s + BATCH] = (cum < u[None, :]).sum(axis=0)
        return times, sites

    results = {}
    for n in NS:
        times, sites = source_sites(n, tau)
        det = rng.random(n) < ETA
        t_obs = float(times[-1])
        row = {}
        keep0 = per_site_deadtime(times, sites, det, 0.0)
        n0 = np.bincount(sites[keep0], minlength=L).astype(float)
        row["td0"] = tv(n0 / n0.sum(), rho_lim)
        for f in TAU_D_FACTORS:
            td = f * tau
            keep = per_site_deadtime(times, sites, det, td)
            nk = np.bincount(sites[keep], minlength=L).astype(float)
            row[f"raw{f}"] = tv(nk / nk.sum(), rho_lim)
            p_cor = invert_deadtime(nk, t_obs, td)
            row[f"cor{f}"] = tv(p_cor, rho_lim)
            row[f"corB{f}"] = tv(p_cor, rho_const)
        results[n] = row
        print(f"n={n:>7d}  td0 {row['td0']:.6f} | " +
              " | ".join(f"td={f:.0f}tau raw {row[f'raw{f}']:.6f} cor {row[f'cor{f}']:.6f}" for f in TAU_D_FACTORS))

    print("-" * 76)
    s_a = slope(NS, [results[n]["td0"] for n in NS])
    print(f"J7a 斜率 = {s_a:.4f} (期望 -0.5+/-0.2), 末档 = {results[NS[-1]]['td0']:.6f} (<0.02)")
    J7a = (abs(s_a + 0.5) <= 0.2) and (results[NS[-1]]["td0"] < 0.02)

    j7b_ok, j7c_ok, j7d_ok = True, True, True
    for f in TAU_D_FACTORS:
        raw = [results[n][f"raw{f}"] for n in NS]
        cor = [results[n][f"cor{f}"] for n in NS]
        s_raw = slope(NS, raw)
        s_cor = slope(NS, cor)
        ratio = cor[-1] / theory_tvd(rho_lim, NS[-1])
        print(f"J7b td={f:.0f}tau: raw 末档 {raw[-1]:.6f} 末两档比 {raw[-1]/raw[-2]:.3f} (<1.5) 末档/噪声 {raw[-1]/theory_tvd(rho_lim, NS[-1]):.2f} (>3) 斜率 {s_raw:.4f} ; "
              f"cor 斜率 {s_cor:.4f} (-0.5+/-0.2) 末档 {cor[-1]:.6f} (<0.02)")
        print(f"J7c td={f:.0f}tau: 末端档/理论 = {ratio:.4f} (0.7 至 1.6)")
        noise = theory_tvd(rho_lim, NS[-1])
        j7b_ok = j7b_ok and (raw[-1] / raw[-2] < 1.5) and (raw[-1] > 3.0 * noise) and (abs(s_cor + 0.5) <= 0.2) and (cor[-1] < 0.02)
        j7c_ok = j7c_ok and (0.7 <= ratio <= 1.6)
        cb = [results[n][f"corB{f}"] for n in NS]
        print(f"J7d td={f:.0f}tau: 对构造剖面末档 {cb[-1]:.6f} vs Delta {dist:.6f} (差 {abs(cb[-1]-dist):.6f})")
        j7d_ok = j7d_ok and (abs(cb[-1] - dist) < 0.02) and (dist > 0.1)

    # J7e：2002 号的八个能量两两最小间隔
    L3 = 12
    KXYZ = [0.15, 0.19, 0.23]
    ev3 = []
    for kk in KXYZ:
        j = np.arange(L3)
        d = j - L3 // 2
        d = np.where(d > L3 / 2, d - L3, d)
        Hx = np.diag(0.5 * kk * d ** 2 + 2.0 * KAPPA)
        Hx += np.diag(-KAPPA * np.ones(L3 - 1), 1) + np.diag(-KAPPA * np.ones(L3 - 1), -1)
        Hx[0, L3 - 1] = -KAPPA
        Hx[L3 - 1, 0] = -KAPPA
        ev3.append(np.linalg.eigh(Hx)[0][:2])
    ex, ey, ez = ev3
    E8 = np.array([ex[a] + ey[b] + ez[cc] for a in (0, 1) for b in (0, 1) for cc in (0, 1)])
    gaps = np.abs(E8[:, None] - E8[None, :])
    mind = float(gaps[gaps > 1e-12].min())
    print(f"J7e 2002 号八能量两两最小间隔 = {mind:.3e} (>1e-6)")
    J7e = mind > 1e-6

    verdict = [("J7a", J7a), ("J7b", j7b_ok), ("J7c", j7c_ok), ("J7d", j7d_ok), ("J7e", J7e)]
    print("=" * 76)
    print("判据：" + "  ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in verdict))
    print(f"合计 {sum(v for _, v in verdict)}/{len(verdict)}")

    # ---------------- 图 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2))
    ax = axes[0, 0]
    ax.loglog(NS, [results[n]["td0"] for n in NS], "o-", label="无死时间")
    ax.plot(NS, results[NS[0]]["td0"] * np.sqrt(NS[0] / NS), "k--", alpha=0.5, label="n^{-1/2} 参考")
    ax.set_xlabel("样本数 n")
    ax.set_ylabel("TVD（vs 份额）")
    ax.set_title("J7a 无装置端到端")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for f in TAU_D_FACTORS:
        ax.loglog(NS, [results[n][f"raw{f}"] for n in NS], "s--", alpha=0.7, label=f"td={f:.0f}tau 未修正")
        ax.loglog(NS, [results[n][f"cor{f}"] for n in NS], "o-", label=f"td={f:.0f}tau 修正后")
    ax.loglog(NS, [results[n]["td0"] for n in NS], "k:", alpha=0.6, label="无死时间")
    ax.set_xlabel("样本数 n")
    ax.set_ylabel("TVD（vs 份额）")
    ax.set_title("J7b 有装置端到端与可逆修正")
    ax.legend(fontsize=7)

    ax = axes[1, 0]
    labels = [f"td={f:.0f}tau" for f in TAU_D_FACTORS]
    raw_l = [results[NS[-1]][f"raw{f}"] for f in TAU_D_FACTORS]
    cor_l = [results[NS[-1]][f"cor{f}"] for f in TAU_D_FACTORS]
    x = np.arange(len(labels))
    ax.bar(x - 0.18, raw_l, 0.36, label="未修正", color="C1", alpha=0.8)
    ax.bar(x + 0.18, cor_l, 0.36, label="修正后", color="C0", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("末档 TVD")
    ax.set_title("J7c 装置残差被压到统计噪声内")
    ax.legend(fontsize=8)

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
    fig.savefig("images/p2003_end_to_end.png", dpi=140)
    print(f"图已存 images/p2003_end_to_end.png，用时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
