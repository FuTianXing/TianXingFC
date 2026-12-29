# -*- coding: utf-8 -*-
r"""
p2217_real_detector_crosstalk_drift.py

[第2217号 P3-12 真实探测器串扰与暗计数漂移] 近邻同时符合通道、分窗扣漂移与联合反解

承接第 2212 号（三维真实探测器端到端，8/8）。第 2212 号覆盖逐站效率不均匀、
均匀暗计数与逐站瘫痪死时间，未覆盖串扰与暗计数时间漂移。本轮新增两类效应：
局域串扰（每个被探测信号以概率 eps 在相邻支撑站产生一个同时伴随事件）与
暗计数份额的四窗线性漂移（delta_0=0.10, beta=1.0，四窗为 0.025/0.075/0.125/0.175）。
判据 T1 至 T8，先立后算。

模型沿用第 2210/2212 号：L=12、K_xyz=[0.15,0.19,0.23]、八本征态随机叠加，
种子 20261205；支撑 1662 站、rho_max=0.011368、tau=9.6893、Delta=0.383348、
TVD(u,rho)=0.756399；邻接为支撑站上简单立方六邻（环面）等权，行和为一。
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
TAU_REF = 9.6893
EPS_LIST = [0.0, 0.05, 0.10, 0.20]
EPS_JOINT = 0.20
DELTA0 = 0.10
BETA = 1.0
NWIN = 4
DW = DELTA0 * (1.0 + BETA * (2.0 * (np.arange(NWIN) + 0.5) / NWIN - 1.0))
A_ETA = 0.6
N_BASE = 210000
SIGMA0 = 0.018824
SIGMA_SMALL = 0.01519
DTC_FRAC = 0.002
ADJ_MEAN = 5.88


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


def tv(p, q):
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


def sample_freq(p, n, rng):
    p = np.asarray(p, dtype=float)
    p = np.clip(p, 0.0, None)
    p = p / p.sum()
    p[-1] = 0.0
    p[-1] = 1.0 - p[:-1].sum()
    p = np.clip(p, 0.0, None)
    p = p / p.sum()
    cnt = rng.multinomial(int(n), p)
    return cnt.astype(float) / cnt.sum()


def build_model():
    rng_model = np.random.default_rng(SEED_MODEL)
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
    rho_full = (np.abs(Psi) ** 2) @ (np.abs(c) ** 2)
    rho_full /= rho_full.sum()
    rho_const_full = np.abs(Psi[:, 0]) ** 2
    rho_const_full /= rho_const_full.sum()
    mask = rho_full > 1e-10
    Ns = int(mask.sum())
    rho = rho_full[mask] / rho_full[mask].sum()
    rho_const = rho_const_full[mask] / rho_const_full[mask].sum()
    u = np.ones(Ns) / Ns
    tau = 2.0 * np.pi / (Ev[1] - Ev[0])
    coords = np.stack([ii[mask], jj[mask], kk[mask]], axis=1)
    coord_to_idx = {tuple(cc): n for n, cc in enumerate(coords)}
    offs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    A = np.zeros((Ns, Ns))
    nb_list = []
    for n, (x, y, z) in enumerate(coords):
        nbs = []
        for dx, dy, dz in offs:
            m = coord_to_idx.get(((x + dx) % L, (y + dy) % L, (z + dz) % L))
            if m is not None:
                nbs.append(m)
        nb_list.append(np.array(nbs, dtype=int))
        A[n, nbs] = 1.0 / len(nbs)
    xc = coords[:, 0].astype(float)
    eta = 0.5 * (1.0 - A_ETA / 2.0 + (A_ETA / 2.0) * np.tanh((xc - JC) / 4.0))
    return dict(rho=rho, rho_const=rho_const, u=u, tau=tau, A=A,
                nb_list=nb_list, eta=eta, Ns=Ns, coords=coords)


def count_near_pairs(times, sites, dtc, adj):
    order = np.argsort(times, kind="stable")
    t = times[order]
    s = sites[order]
    n = len(t)
    pairs = 0
    for i in range(n):
        j = i + 1
        while j < n and t[j] - t[i] < dtc:
            if adj[s[i], s[j]]:
                pairs += 1
            j += 1
    return pairs


def strain(sites):
    return np.bincount(sites, minlength=0).astype(float)


def main():
    t0 = time.time()
    md = build_model()
    rho = md["rho"]
    rho_const = md["rho_const"]
    u = md["u"]
    tau = md["tau"]
    A = md["A"]
    nb_list = md["nb_list"]
    eta = md["eta"]
    Ns = md["Ns"]
    Arho = A @ rho
    tvd_u_rho = tv(u, rho)
    delta_ref = tv(rho, rho_const)
    tvd_A_rho = tv(Arho, rho)
    tvd_A_u = tv(Arho, u)
    adj = A > 0
    dtc = DTC_FRAC * tau
    print("=" * 78)
    print("第2217号 P3-12真实探测器串扰与暗计数漂移：近邻符合通道、分窗扣漂移与联合反解")
    print("=" * 78)
    print(f"支撑={Ns}, rho_max={rho.max():.6f}, tau={tau:.4f}, "
          f"TVD(u,rho)={tvd_u_rho:.6f}, Delta={delta_ref:.6f}")
    print(f"邻接: 行和偏差={np.abs(A.sum(axis=1)-1).max():.2e}, "
          f"TVD(A rho,rho)={tvd_A_rho:.6f}, TVD(A rho,u)={tvd_A_u:.6f}, "
          f"平均邻数={(A>0).sum(axis=1).mean():.3f}")
    res = {}

    # ---------------- T1 冒烟与基准复现 ----------------
    adj_ok = (abs(rho.max() - 0.011368) < 1e-6 and Ns == 1662 and
              abs(tvd_u_rho - 0.756399) < 1e-6 and abs(delta_ref - 0.383348) < 1e-6 and
              abs(tau - TAU_REF) < 1e-3 and abs(tvd_A_rho - 0.092081) < 1e-6 and
              np.abs(A.sum(axis=1) - 1.0).max() < 1e-12 and
              abs((A > 0).sum(axis=1).mean() - ADJ_MEAN) < 0.01 and
              np.min((A > 0).sum(axis=1)) >= 3)
    print("-" * 78)
    print(f"T1 基准: rho_max={rho.max():.6f}, 支撑={Ns}, TVD(u,rho)={tvd_u_rho:.6f}, "
          f"Delta={delta_ref:.6f}, tau={tau:.4f}, TVD(A rho,rho)={tvd_A_rho:.6f}, "
          f"平均邻数={(A>0).sum(axis=1).mean():.3f} -> {'通过' if adj_ok else '失败'}")
    res["T1"] = adj_ok

    # ---------------- T2 局域串扰的单站弱签名 ----------------
    print("-" * 78)
    rng2 = np.random.default_rng(20270101)
    t2_ana, t2_sim = [], []
    for eps in EPS_LIST:
        ana = eps / (1.0 + eps) * tvd_A_rho
        p = (rho + eps * Arho) / (1.0 + eps)
        vals = [tv(sample_freq(p, 8000000, rng2), rho) for _ in range(3)]
        t2_ana.append(ana)
        t2_sim.append(float(np.mean(vals)))
        print(f"T2 eps={eps:.2f}: 解析TVD={ana:.6f}, 抽样TVD={t2_sim[-1]:.6f}（3 次均值）")
    t2_mono = all(t2_sim[i] < t2_sim[i + 1] for i in range(len(t2_sim) - 1))
    t2_diff = max(abs(t2_sim[i] - t2_ana[i]) for i in range(len(EPS_LIST)))
    t2_ok = (t2_mono and t2_diff < 0.006 and t2_sim[-1] < 0.03 and t2_ana[-1] < SIGMA0)
    print(f"T2 单调={t2_mono}, 与解析最大差={t2_diff:.6f} (<0.006), "
          f"末档={t2_sim[-1]:.6f} (<0.03), 末档解析={t2_ana[-1]:.6f} < sigma0={SIGMA0:.6f} "
          f"（单站近盲） -> {'通过' if t2_ok else '失败'}")
    res["T2"] = t2_ok

    # ---------------- T3 近邻同时符合率测串扰 ----------------
    print("-" * 78)
    rng3 = np.random.default_rng(20270102)
    ns_stream = 300000
    C_near, eps_hat_list = [], []
    for eps in EPS_LIST:
        st = rng3.multinomial(ns_stream, _norm_last(rho))
        sites = np.repeat(np.arange(Ns), st)
        tt = np.cumsum(rng3.exponential(tau, size=ns_stream))
        if eps > 0:
            ncomp = int(rng3.binomial(ns_stream, eps))
            who = rng3.choice(ns_stream, size=ncomp, replace=False)
            cst = np.array([nb_list[s][rng3.integers(len(nb_list[s]))] for s in sites[who]], dtype=int)
            all_t = np.concatenate([tt, tt[who]])
            all_s = np.concatenate([sites, cst])
        else:
            all_t = tt
            all_s = sites
        pairs = count_near_pairs(all_t, all_s, dtc, adj)
        C = pairs / len(all_t)
        C_near.append(C)
        eps_hat_list.append(C / (1.0 - C))
        print(f"T3 eps={eps:.2f}: N_evt={len(all_t)}, near_pairs={pairs}, "
              f"C_near={C:.5f}, 期望={eps/(1+eps):.5f}, eps_hat={eps_hat_list[-1]:.5f}")
    # 暗计数对照
    p_dark_ctrl = (1.0 - DELTA0) * rho + DELTA0 * u
    st_d = rng3.multinomial(ns_stream, _norm_last(p_dark_ctrl))
    sites_d = np.repeat(np.arange(Ns), st_d)
    t_d = np.cumsum(rng3.exponential(tau, size=ns_stream))
    pairs_d = count_near_pairs(t_d, sites_d, dtc, adj)
    C_dark = pairs_d / ns_stream
    t3_err = max(abs(C_near[i] - EPS_LIST[i] / (1.0 + EPS_LIST[i])) for i in range(len(EPS_LIST)))
    t3_ehat_err = max(abs(eps_hat_list[i] - EPS_LIST[i]) for i in range(len(EPS_LIST)))
    t3_ok = (t3_err < 0.005 and t3_ehat_err < 0.01 and C_dark < 0.003)
    print(f"T3 与解析最大差={t3_err:.5f} (<0.005), eps_hat 最大差={t3_ehat_err:.5f} (<0.01), "
          f"暗计数对照={C_dark:.5f} (<0.003) -> {'通过' if t3_ok else '失败'}")
    res["T3"] = t3_ok

    # ---------------- T4 通道正交与均匀退化 ----------------
    print("-" * 78)
    eps = EPS_JOINT
    delta_eq = eps / (1.0 + eps)
    p_uni = (rho + eps * u) / (1.0 + eps)
    p_dark_eq = (1.0 - delta_eq) * rho + delta_eq * u
    uni_diff = float(np.max(np.abs(p_uni - p_dark_eq)))
    p_loc = (rho + eps * Arho) / (1.0 + eps)
    loc_dark_dist = tv(p_loc, p_dark_eq)
    C_loc = C_near[EPS_LIST.index(eps)]
    t4_ok = (uni_diff < 1e-12 and loc_dark_dist > 0.05 and C_loc > 0.04 and C_dark < 0.003)
    print(f"T4 均匀串扰与暗计数最大差={uni_diff:.2e} (<1e-12), 局域串扰与同量暗计数 TVD={loc_dark_dist:.5f} (>0.05), "
          f"对率局域={C_loc:.5f} (>0.04) vs 暗计数={C_dark:.5f} (<0.003) -> {'通过' if t4_ok else '失败'}")
    res["T4"] = t4_ok

    # ---------------- T5 串扰反解与误判边界 ----------------
    print("-" * 78)
    Mmat = np.eye(Ns) + eps * A
    q_ana = np.linalg.solve(Mmat, (1.0 + eps) * p_loc)
    q_ana = np.clip(q_ana, 0.0, None)
    q_ana /= q_ana.sum()
    t5_ana_inv = tv(q_ana, rho)
    rng5 = np.random.default_rng(20270103)
    freq_p = sample_freq(p_loc, 8000000, rng5)
    eps_use = eps_hat_list[EPS_LIST.index(eps)]
    q_s = np.linalg.solve(np.eye(Ns) + eps_use * A, (1.0 + eps_use) * freq_p)
    q_s = np.clip(q_s, 0.0, None)
    q_s /= q_s.sum()
    t5_sim_inv = tv(q_s, rho)
    t5_uncorr = tv(freq_p, rho)
    delta_xt = eps / (1.0 + eps)
    r_wrong = (p_loc - delta_xt * u) / (1.0 - delta_xt)
    r_wrong = np.clip(r_wrong, 0.0, None)
    r_wrong /= r_wrong.sum()
    t5_wrong = tv(r_wrong, rho)
    t5_ok = (t5_ana_inv < 1e-12 and t5_sim_inv < 0.01 and t5_wrong > 0.02)
    print(f"T5 解析反解差={t5_ana_inv:.2e} (<1e-12), 抽样反解={t5_sim_inv:.6f} (<0.01), "
          f"未修正={t5_uncorr:.6f}, 误当暗计数扣除残差={t5_wrong:.6f} (>0.02) -> {'通过' if t5_ok else '失败'}")
    res["T5"] = t5_ok

    # ---------------- T6 暗计数时间漂移与分窗 ----------------
    print("-" * 78)
    rng6 = np.random.default_rng(20270104)
    n_win = 300000
    reps = 3
    win_tvd = np.zeros((reps, NWIN))
    corr_win = np.zeros((reps, NWIN))
    no_win = np.zeros((reps, NWIN))
    firstlast = np.zeros(reps)
    mix_tvd = np.zeros(reps)
    for rr in range(reps):
        freqs = []
        for w in range(NWIN):
            f = sample_freq((1.0 - DW[w]) * rho + DW[w] * u, n_win, rng6)
            freqs.append(f)
            win_tvd[rr, w] = tv(f, rho)
            r_hat = (f - DW[w] * u) / (1.0 - DW[w])
            r_hat = np.clip(r_hat, 0.0, None)
            r_hat /= r_hat.sum()
            corr_win[rr, w] = tv(r_hat, rho)
            r_nw = (f - DELTA0 * u) / (1.0 - DELTA0)
            r_nw = np.clip(r_nw, 0.0, None)
            r_nw /= r_nw.sum()
            no_win[rr, w] = tv(r_nw, rho)
        firstlast[rr] = tv(freqs[0], freqs[NWIN - 1])
        mix = np.mean(freqs, axis=0)
        mix_tvd[rr] = tv(mix, rho)
    win_mean = win_tvd.mean(axis=0)
    corr_mean = corr_win.mean(axis=0)
    nowin_mean = no_win.mean(axis=0)
    ana_win = np.array([tv((1.0 - d) * rho + d * u, rho) for d in DW])
    # 汇总恒等：等权混合四窗 = 平均 delta 的静态分布
    p_mix_ana = np.mean([(1.0 - d) * rho + d * u for d in DW], axis=0)
    p_static = (1.0 - DELTA0) * rho + DELTA0 * u
    mix_ident = float(np.max(np.abs(p_mix_ana - p_static)))
    static_tvd = tv(p_static, rho)
    ana_firstlast = tv((1.0 - DW[0]) * rho + DW[0] * u, (1.0 - DW[-1]) * rho + DW[-1] * u)
    t6_mono = all(win_mean[i] < win_mean[i + 1] for i in range(NWIN - 1))
    t6_diff = float(np.max(np.abs(win_mean - ana_win)))
    for w in range(NWIN):
        print(f"T6 窗{w}: delta={DW[w]:.3f}, 解析={ana_win[w]:.6f}, 未修正={win_mean[w]:.6f}, "
              f"分窗扣后={corr_mean[w]:.6f}, 不分窗扣后={nowin_mean[w]:.6f}")
    print(f"T6 首末互差={firstlast.mean():.5f} (解析 {ana_firstlast:.5f}), 汇总TV D={mix_tvd.mean():.5f} "
          f"(静态={static_tvd:.5f}), 汇总恒等差={mix_ident:.2e}")
    t6_ok = (t6_mono and t6_diff < 0.02 and win_mean[-1] > 0.10 and firstlast.mean() > 0.08 and
             abs(mix_tvd.mean() - static_tvd) < 0.02 and mix_ident < 1e-12 and
             np.max(corr_mean) < 0.04 and np.max(nowin_mean) > 0.05)
    print(f"T6 通过判据: 单调={t6_mono}, 与解析最大差={t6_diff:.5f} (<0.02), 末档={win_mean[-1]:.5f} (>0.10), "
          f"分窗最大残差={np.max(corr_mean):.5f} (<0.04), 不分窗最大残差={np.max(nowin_mean):.5f} (>0.05) "
          f"-> {'通过' if t6_ok else '失败'}")
    res["T6"] = t6_ok

    # ---------------- T7 漂移可辨识边界 ----------------
    print("-" * 78)
    a_alt = 0.01
    rho_alt = (1.0 - a_alt) * rho + a_alt * u
    dw_alt = (DW - a_alt) / (1.0 - a_alt)
    alt_diff = 0.0
    for w in range(NWIN):
        p_true = (1.0 - DW[w]) * rho + DW[w] * u
        p_alt = (1.0 - dw_alt[w]) * rho_alt + dw_alt[w] * u
        alt_diff = max(alt_diff, float(np.max(np.abs(p_true - p_alt))))
    tvd_alt = tv(rho_alt, rho)
    a_bad = 0.05
    dw_bad = (DW[0] - a_bad) / (1.0 - a_bad)
    rng7 = np.random.default_rng(20270105)
    beta_hats = []
    xw = 2.0 * (np.arange(NWIN) + 0.5) / NWIN - 1.0
    dvec = u - rho
    dnorm = float(np.dot(dvec, dvec))
    for rr in range(reps):
        est = []
        for w in range(NWIN):
            f = sample_freq((1.0 - DW[w]) * rho + DW[w] * u, n_win, rng7)
            est.append(float(np.dot(f - rho, dvec) / dnorm))
        slope = float(np.polyfit(xw, est, 1)[0])
        beta_hats.append(slope / DELTA0)
    beta_mean = float(np.mean(beta_hats))
    t7_ok = (alt_diff < 1e-12 and tvd_alt > 0.005 and dw_bad < 0.0 and abs(beta_mean - 1.0) < 0.1)
    print(f"T7 替代族最大差={alt_diff:.2e} (<1e-12), 份额 TVD={tvd_alt:.6f} (>0.005), "
          f"a=0.05 给 delta'_1={dw_bad:.4f} (<0), beta_hat={np.round(beta_hats,4).tolist()} "
          f"均值={beta_mean:.4f} -> {'通过' if t7_ok else '失败'}")
    res["T7"] = t7_ok

    # ---------------- T8 联合反解与恒真对照 ----------------
    print("-" * 78)
    rng8 = np.random.default_rng(20270106)
    q_eff = eta * rho
    q_eff = q_eff / q_eff.sum()
    Aq_eff = A @ q_eff
    r_xt = (q_eff + eps * Aq_eff) / (1.0 + eps)

    def inv_joint(freq, d, use_xt=True, use_eta=True):
        r_hat = (freq - d * u) / (1.0 - d)
        r_hat = np.clip(r_hat, 0.0, None)
        r_hat /= r_hat.sum()
        if use_xt:
            q_hat = np.linalg.solve(Mmat, (1.0 + eps) * r_hat)
            q_hat = np.clip(q_hat, 0.0, None)
            q_hat /= q_hat.sum()
        else:
            q_hat = r_hat
        if use_eta:
            rho_hat = q_hat / eta
            rho_hat = np.clip(rho_hat, 0.0, None)
            rho_hat /= rho_hat.sum()
        else:
            rho_hat = q_hat
        return rho_hat

    corr_j = np.zeros((reps, NWIN))
    nowin_j = np.zeros((reps, NWIN))
    const_j = np.zeros(reps)
    for rr in range(reps):
        hats = []
        for w in range(NWIN):
            f = sample_freq((1.0 - DW[w]) * r_xt + DW[w] * u, n_win, rng8)
            rh = inv_joint(f, DW[w], True, True)
            corr_j[rr, w] = tv(rh, rho)
            hats.append(rh)
            r_nw = inv_joint(f, DELTA0, True, True)
            nowin_j[rr, w] = tv(r_nw, rho)
        rh_mean = np.mean(hats, axis=0)
        rh_mean /= rh_mean.sum()
        const_j[rr] = tv(rh_mean, rho_const)
    corr_j_mean = corr_j.mean(axis=0)
    nowin_j_mean = nowin_j.mean(axis=0)
    # 率层缺项（无噪）
    rate_missing = {}
    max_missing_dark = 0.0
    max_missing_xt = 0.0
    max_missing_eta = 0.0
    for w in range(NWIN):
        p_true = (1.0 - DW[w]) * r_xt + DW[w] * u
        # 缺分窗暗计数
        rh = inv_joint(p_true, DELTA0, True, True)
        max_missing_dark = max(max_missing_dark, tv(rh, rho))
        # 缺串扰
        rh = inv_joint(p_true, DW[w], False, True)
        max_missing_xt = max(max_missing_xt, tv(rh, rho))
        # 缺效率
        rh = inv_joint(p_true, DW[w], True, False)
        max_missing_eta = max(max_missing_eta, tv(rh, rho))
    rate_missing["dark"] = max_missing_dark
    rate_missing["xt"] = max_missing_xt
    rate_missing["eta"] = max_missing_eta
    const_diff = float(np.mean(np.abs(const_j - delta_ref)))
    t8_ok = (np.max(corr_j_mean) < 0.04 and np.mean(corr_j_mean) < 0.035 and
             max_missing_dark > 0.05 and max_missing_xt > 0.01 and
             max_missing_eta > 0.05 and const_diff < 0.05)
    print(f"T8 正确反解各窗残差={np.round(corr_j_mean,5).tolist()} "
          f"(max={np.max(corr_j_mean):.5f}<0.04, mean={np.mean(corr_j_mean):.5f}<0.035)")
    print(f"T8 不分窗暗计数残差={np.round(nowin_j_mean,5).tolist()}")
    print(f"T8 率层缺项: 缺分窗暗计数={max_missing_dark:.5f} (>0.05), 缺串扰={max_missing_xt:.5f} (>0.01), "
          f"缺效率={max_missing_eta:.5f} (>0.05)")
    print(f"T8 恒真对照: 修正后对构造剖面={np.mean(const_j):.6f} vs Delta={delta_ref:.6f}, "
          f"差={const_diff:.6f} (<0.05) -> {'通过' if t8_ok else '失败'}")
    res["T8"] = t8_ok

    # ---------------- 汇总 ----------------
    print("=" * 78)
    npass = sum(1 for k in ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"] if res.get(k))
    print(f"总判定: {npass}/8 通过; 耗时={time.time()-t0:.2f}s")
    for k in ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]:
        print(f"  {k}: {'通过' if res[k] else '失败'}")

    make_figure(EPS_LIST, t2_ana, t2_sim, C_near, C_dark, DW, ana_win, win_mean,
                corr_mean, nowin_mean, corr_j_mean, max_missing_dark, max_missing_xt,
                max_missing_eta, SIGMA0)
    return npass


def _norm_last(p):
    p = np.asarray(p, dtype=float)
    p = p / p.sum()
    p[-1] = 0.0
    p[-1] = 1.0 - p[:-1].sum()
    p = np.clip(p, 0.0, None)
    return p / p.sum()


def make_figure(eps_list, t2_ana, t2_sim, C_near, C_dark, dw, ana_win, win_mean,
                corr_mean, nowin_mean, corr_j_mean, miss_dark, miss_xt, miss_eta, sigma0):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    ax = axes[0, 0]
    ax.plot(eps_list, t2_ana, "k-", label="解析 (eps/(1+eps))TVD(A rho,rho)")
    ax.plot(eps_list, t2_sim, "ro-", label="抽样")
    ax.axhline(sigma0, color="gray", ls="--", label="N=210k 噪声底")
    ax.set_xlabel("串扰概率 eps")
    ax.set_ylabel("单站 TVD")
    ax.set_title("T2 局域串扰的单站弱签名")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    xx = np.linspace(0, 0.2, 50)
    ax.plot(xx, xx / (1 + xx), "k-", label="eps/(1+eps)")
    ax.plot(eps_list, C_near, "bo-", label="近邻同时对率")
    ax.plot([0.2], [C_dark], "s", color="darkgreen", label="暗计数对照")
    ax.set_xlabel("串扰概率 eps")
    ax.set_ylabel("C_near")
    ax.set_title("T3 近邻同时符合通道")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    x = np.arange(len(dw))
    ax.plot(x, ana_win, "k--", label="解析未修正")
    ax.plot(x, win_mean, "ro-", label="抽样未修正")
    ax.plot(x, corr_mean, "gs-", label="分窗扣后")
    ax.plot(x, nowin_mean, "m^-", label="不分窗扣后")
    ax.set_xticks(x)
    ax.set_xticklabels([f"w{i+1}\nδ={d:.3f}" for i, d in enumerate(dw)])
    ax.set_ylabel("对 ρ 的 TVD")
    ax.set_title("T6 暗计数漂移与分窗必要性")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    labels = ["联合正确", "缺分窗暗计数", "缺串扰", "缺效率"]
    vals = [max(corr_j_mean), miss_dark, miss_xt, miss_eta]
    colors = ["tab:blue", "tab:red", "tab:orange", "tab:purple"]
    ax.bar(range(len(vals)), vals, color=colors)
    ax.axhline(0.04, color="gray", ls="--", label="正确反解阈值 0.04")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("残差 TVD")
    ax.set_title("T8 联合反解与缺项残差")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig("images/p2217_real_detector_crosstalk_drift.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
