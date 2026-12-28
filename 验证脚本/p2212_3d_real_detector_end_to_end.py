# -*- coding: utf-8 -*-
r"""
p2212_3d_real_detector_end_to_end.py

[第2212号 P3-12三维真实探测器端到端] 三维端到端整链接入三类真实探测器效应

承接第 2210 号（三维端到端整链，6/6）与第 2208 号（一维真实探测器装置响应层，
8/8）。第 2210 号三维端到端只含均匀效率与逐站非瘫痪死时间；第 2208 号把逐站
效率不均匀、均匀暗计数与瘫痪型死时间接进一维装置响应层。本轮把三类效应接入
三维端到端，形成三维真实探测器端到端判据。

模型：三维可分离束缚格点 L=12、K_xyz=[0.15,0.19,0.23]、八个本征态随机叠加
（权重相位沿用第 2002 号种子 20261205，rho_lim 与第 2002/2210 号同，支撑 1662
站、rho_max=0.011368、Delta=0.383348）；事件流独立种子 20261231，泊松率 1/tau
（tau=9.6893），每事件按 |psi_j(t)|^2 选站。基础探测效率 eta0=0.5。三类效应：
逐站效率不均匀 eta_j(a)=0.5*(1-a/2+(a/2)*tanh((x_j-JC)/4))，a in {0,0.25,0.45,0.6}；
均匀暗计数每站率 d（delta=L*d/(eta0*lambda+L*d)）；逐站瘫痪型死时间
tau_d in {96*tau, 108*tau}（x_max=eta0*rho_max*f=0.546/0.614，y_max<1/e）。

判据（先立，再实现）
--------------------
K1 三维效率不均匀与平场修正：a 四档，无死时间无暗计数。未修正 TVD 随 a 单调、
    末档 >0.05；已知平场 eta_j 修正后各档 <0.03；末档未修正减修正 >0.05。
K2 三维未知效率不可辨识：a=0.6、alpha=0.6，替代份额 rho_alt ∝ rho*eta^alpha
    与 eta_alt ∝ eta^(1-alpha) 给同一观测分布（差 <1e-12），份额 TVD >0.03；
    误把效率当均匀的观测 TVD >0.03。
K3 三维暗计数偏置与扣除：delta in {0.02,0.04,0.06,0.10}，未扣 TVD 随 delta
    单调、与解析 delta*TVD(u,rho) 最大差 <0.015；扣除后各档 <0.03；末档消偏 >0.6。
K4 三维暗计数容许上限解析对表：TVD(delta)=delta*TVD(u,rho) 在 delta in [0,0.2]
    网格与数值最大差 <1e-12；阈值 0.02 的解析 delta_max 与数值交点相对差 <2%，
    给出每站暗计数上限 d_max。
K5 三维逐站瘫痪死时间与 Lambert W 反解：f in {96,108}，事件流探测效率 eta0=0.5。
    未修正 TVD 停平台（末两档比 <1.5、末档 >3 倍未修正理论噪声）；高档 n>=62500
    的 y_max<1/e（低 n 档噪声可使 y 超 1/e，记不可反解边界）；Lambert W 主支反解后
    高档按 n^-1/2（斜率 -0.5+/-0.2）、末档 <0.05、残差/修正理论噪声比 0.7 至 1.6。
K6 三维联合标定：a=0.6、delta=0.02、f=96 同时作用（事件流探测按 eta_j、暗计数
    均匀加、逐站瘫痪死时间）。未修正 TVD >0.08；联合反解（Lambert W 解 s_j，
    扣 d，除 eta_j）后 TVD <0.12 且比未修正小 >2 倍；缺平场标定（除 eta0 均匀）
    对照 TVD >0.05。
K7 恒真对照：联合修正后对构造剖面 rho_const 的 TVD 末档与 Delta=0.383348
    差 <0.05（三维联合修正噪声较大，阈值按联合噪声预算）。
K8 死时间类型误判（解析率层，f=112）：瘫痪数据正确反解 TVD <0.005，错套非瘫痪
    反解 TVD >0.02；非瘫痪数据错套瘫痪反解时 max(y)>1/e 判无实解（类型不匹配）。

确定性种子：模型 20261205，事件流 20261231。图存 images/p2212_3d_real_detector_end_to_end.png。
"""
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import lambertw

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

L = 12
JC = L // 2
KAPPA = 1.0
KXYZ = [0.15, 0.19, 0.23]
M = 8
SEED_MODEL = 20261205
SEED = 20261231
NS = np.array([10000, 25000, 62500, 156250, 390625])
REPS = 3
BATCH = 1000
ETA0 = 0.5
A_LIST = [0.0, 0.25, 0.45, 0.6]
DELTA_LIST = [0.02, 0.04, 0.06, 0.10]
TAU_D_FACTORS = [96.0, 108.0]
N_DET = 210000
JOINT_A = 0.6
JOINT_DELTA = 0.02
JOINT_F = 96.0
REF_DELTA = 0.383348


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


def theory_tvd_par(p, n, f):
    """瘫痪反解后的修正噪声近似：p 为观测分布，x 满足 p ∝ rho*exp(-x) 的反解。"""
    # 用观测分布 p 与 f 的近似：x_j ≈ -W_0(-y_j) 的近似在调用处另行给出；此处用保守放大
    x = ETA0 * p * f
    amp = np.exp(x) / np.clip(1.0 - x, 1e-3, None)
    return float(np.sum(np.sqrt(p * (1.0 - p)) * amp) / np.sqrt(2.0 * np.pi * n))


def per_site_paralyzable(times, sites, tau_d, nsite):
    """逐站瘫痪死时间：每个探测到达都更新 t_last，间隔 > tau_d 才记录。"""
    keep = np.zeros(len(times), dtype=bool)
    t_last = np.full(nsite, -np.inf)
    for i in range(len(times)):
        j = sites[i]
        if times[i] - t_last[j] > tau_d:
            keep[i] = True
        t_last[j] = times[i]
    return keep


def invert_paralyzable(n, t_obs, tau_d, eta=None, d=0.0):
    r_obs = n / t_obs
    y = r_obs * tau_d
    ymax = float(y.max())
    if ymax >= 1.0 / np.e:
        return None, ymax
    x = -lambertw(-y, 0).real
    s = x / tau_d
    if eta is None:
        rho = s
    else:
        rho = (s - d) / eta
    rho = np.clip(rho, 0.0, None)
    return rho / rho.sum(), ymax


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
    rho = rho_lim[mask] / rho_lim[mask].sum()
    rho_const_sub = rho_const[mask] / rho_const[mask].sum()
    Psi_sub = Psi[mask, :]
    xc = ii[mask].astype(float)
    u = np.ones(Lsub) / Lsub
    tau = 2.0 * np.pi / (Ev[1] - Ev[0])
    print("=" * 78)
    print("第2212号 P3-12三维真实探测器端到端：效率不均匀、暗计数与瘫痪死时间")
    print("=" * 78)
    print(f"L={L}, 支撑={Lsub}, rho_max={rho.max():.6f}, tau={tau:.4f}, Delta={dist:.6f}")

    def eta_profile(a):
        return ETA0 * (1.0 - a / 2.0 + (a / 2.0) * np.tanh((xc - JC) / 4.0))

    def sample_freq(p, n=N_DET):
        nn = rng.multinomial(n, p)
        return nn.astype(float) / nn.sum()

    # ---------------- K1：逐站效率不均匀与平场修正 ----------------
    print("-" * 78)
    tv_e_un, tv_e_cor = [], []
    for a in A_LIST:
        eta = eta_profile(a)
        p = rho * eta
        p = p / p.sum()
        freq = sample_freq(p)
        cor = freq / eta
        cor = cor / cor.sum()
        tv_e_un.append(tv(freq, rho))
        tv_e_cor.append(tv(cor, rho))
        print(f"K1 a={a:>4.2f}  eta范围=[{eta.min():.3f},{eta.max():.3f}]  "
              f"未修正TVD={tv_e_un[-1]:.6f}  平场修正TVD={tv_e_cor[-1]:.6f}")
    mono_e = all(tv_e_un[i] < tv_e_un[i + 1] for i in range(len(tv_e_un) - 1))
    print(f"K1 单调={mono_e}, 末档未修正={tv_e_un[-1]:.6f} (>0.05), 修正max={max(tv_e_cor):.6f} (<0.03), "
          f"末档差={tv_e_un[-1]-tv_e_cor[-1]:.6f} (>0.05)")

    # ---------------- K2：未知效率不可辨识 ----------------
    print("-" * 78)
    eta2 = eta_profile(0.6)
    p_obs = rho * eta2
    p_obs = p_obs / p_obs.sum()
    alpha = 0.6
    rho_alt = rho * eta2 ** alpha
    rho_alt = rho_alt / rho_alt.sum()
    eta_alt = eta2 ** (1.0 - alpha)
    p_alt = rho_alt * eta_alt
    p_alt = p_alt / p_alt.sum()
    diff_obs = float(np.max(np.abs(p_obs - p_alt)))
    tv_rho_alt = tv(rho, rho_alt)
    tv_wrong_uniform = tv(p_obs, rho)
    print(f"K2 alpha={alpha}: 观测分布最大差={diff_obs:.3e} (<1e-12), "
          f"份额TVD={tv_rho_alt:.6f} (>0.03), 误当均匀TVD={tv_wrong_uniform:.6f} (>0.03)")

    # ---------------- K3：暗计数偏置与扣除 ----------------
    print("-" * 78)
    C_u_rho = tv(u, rho)
    tv_d_un, tv_d_cor, tv_d_pred = [], [], []
    for de in DELTA_LIST:
        p = (1.0 - de) * rho + de * u
        pred = de * C_u_rho
        freq = sample_freq(p)
        cor = (freq - de / Lsub) / (1.0 - de)
        cor = np.clip(cor, 0.0, None)
        cor = cor / cor.sum()
        tv_d_un.append(tv(freq, rho))
        tv_d_cor.append(tv(cor, rho))
        tv_d_pred.append(pred)
        print(f"K3 delta={de:.3f}  未扣TVD={tv_d_un[-1]:.6f}  解析={pred:.6f}  扣除TVD={tv_d_cor[-1]:.6f}")
    mono_d = all(tv_d_un[i] < tv_d_un[i + 1] for i in range(len(tv_d_un) - 1))
    max_pred_diff = max(abs(tv_d_un[i] - tv_d_pred[i]) for i in range(len(DELTA_LIST)))
    cut_d = 1.0 - tv_d_cor[-1] / max(tv_d_un[-1], 1e-12)
    print(f"K3 单调={mono_d}, 与解析最大差={max_pred_diff:.6f} (<0.015), 扣除max={max(tv_d_cor):.6f} (<0.03), "
          f"末档消偏={cut_d:.4f} (>0.6)")

    # ---------------- K4：暗计数容许上限解析 ----------------
    print("-" * 78)
    deltas = np.linspace(0.0, 0.2, 2001)
    tv_grid = np.array([tv((1.0 - de) * rho + de * u, rho) for de in deltas])
    tv_ana = deltas * C_u_rho
    max_ana_diff = float(np.max(np.abs(tv_grid - tv_ana)))
    delta_max_ana = 0.02 / C_u_rho
    idx = np.where(tv_grid >= 0.02)[0]
    if len(idx) > 0 and idx[0] > 0:
        i0 = idx[0]
        delta_max_num = float(deltas[i0 - 1] + (0.02 - tv_grid[i0 - 1]) /
                              (tv_grid[i0] - tv_grid[i0 - 1]) * (deltas[i0] - deltas[i0 - 1]))
    else:
        delta_max_num = float("nan")
    rel_dm = abs(delta_max_num - delta_max_ana) / delta_max_ana
    d_max = delta_max_ana * ETA0 / (tau * Lsub * (1.0 - delta_max_ana))
    print(f"K4 TVD(delta)与解析最大差={max_ana_diff:.3e} (<1e-12), delta_max解析={delta_max_ana:.6f}, "
          f"数值={delta_max_num:.6f}, 相对差={rel_dm:.4e} (<0.02), d_max={d_max:.3e}")

    # ---------------- 事件流：K5 瘫痪与 K6 联合 ----------------
    print("-" * 78)
    print(f"事件流：种子 {SEED}, NS={NS.tolist()}, REPS={REPS}")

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
            uu = rng.random(len(t))
            sites[s:s + BATCH] = (cum < uu[None, :]).sum(axis=0)
        return times, sites

    res = {}
    for n in NS:
        acc = {}
        for f in TAU_D_FACTORS:
            acc[f"raw{f}"] = []
            acc[f"cor{f}"] = []
            acc[f"corB{f}"] = []
            acc[f"ymax{f}"] = []
        acc["rawJ"] = []
        acc["corJ"] = []
        acc["corBJ"] = []
        acc["noplaneJ"] = []
        acc["ymaxJ"] = []
        for _ in range(REPS):
            times, sites = source_sites(n)
            t_obs = float(times[-1])
            det0 = rng.random(n) < ETA0
            times_d = times[det0]
            sites_d = sites[det0]
            # K5：逐站瘫痪
            for f in TAU_D_FACTORS:
                td = f * tau
                keep = per_site_paralyzable(times_d, sites_d, td, Lsub)
                nk = np.bincount(sites_d[keep], minlength=Lsub).astype(float)
                raw = tv(nk / nk.sum(), rho)
                rho_hat, ymax = invert_paralyzable(nk, t_obs, td)
                if rho_hat is None:
                    rho_hat = np.ones(Lsub) / Lsub
                acc[f"raw{f}"].append(raw)
                acc[f"cor{f}"].append(tv(rho_hat, rho))
                acc[f"corB{f}"].append(tv(rho_hat, rho_const_sub))
                acc[f"ymax{f}"].append(ymax)
            # K6：联合 a=0.6、delta=0.02、f=96
            etaJ = eta_profile(JOINT_A)
            detJ = rng.random(n) < etaJ[sites]
            times_s = times[detJ]
            sites_s = sites[detJ]
            n_sig = len(times_s)
            n_dark = rng.poisson(n_sig * JOINT_DELTA / (1.0 - JOINT_DELTA))
            t_dark = rng.uniform(0.0, t_obs, size=n_dark)
            s_dark = rng.integers(0, Lsub, size=n_dark)
            times_all = np.concatenate([times_s, t_dark])
            sites_all = np.concatenate([sites_s, s_dark])
            order = np.argsort(times_all)
            times_all = times_all[order]
            sites_all = sites_all[order]
            tdJ = JOINT_F * tau
            keepJ = per_site_paralyzable(times_all, sites_all, tdJ, Lsub)
            nkJ = np.bincount(sites_all[keepJ], minlength=Lsub).astype(float)
            rawJ = tv(nkJ / nkJ.sum(), rho)
            d_site = JOINT_DELTA * ETA0 / (tau * Lsub * (1.0 - JOINT_DELTA))
            rhoJ, ymaxJ = invert_paralyzable(nkJ, t_obs, tdJ, eta=etaJ, d=d_site)
            if rhoJ is None:
                rhoJ = np.ones(Lsub) / Lsub
            rhoJ_np, _ = invert_paralyzable(nkJ, t_obs, tdJ, eta=np.full(Lsub, ETA0), d=d_site)
            if rhoJ_np is None:
                rhoJ_np = np.ones(Lsub) / Lsub
            acc["rawJ"].append(rawJ)
            acc["corJ"].append(tv(rhoJ, rho))
            acc["corBJ"].append(tv(rhoJ, rho_const_sub))
            acc["noplaneJ"].append(tv(rhoJ_np, rho))
            acc["ymaxJ"].append(ymaxJ)
        res[n] = {k: float(np.mean(v)) for k, v in acc.items()}
        print(f"n={n:>7d}  " + " | ".join(
            f"f={f:.0f}: raw {res[n][f'raw{f}']:.5f} cor {res[n][f'cor{f}']:.5f} ymax {res[n][f'ymax{f}']:.4f}"
            for f in TAU_D_FACTORS) +
            f" | J: raw {res[n]['rawJ']:.5f} cor {res[n]['corJ']:.5f} noplane {res[n]['noplaneJ']:.5f}")

    # 理论噪声（K5 观测事件数约 0.5n）
    n_det_eff = ETA0 * NS[-1]
    sigma0 = theory_tvd(rho, n_det_eff)
    print("-" * 78)
    k5_ok, k5_ratios = True, []
    for f in TAU_D_FACTORS:
        raw = [res[n][f"raw{f}"] for n in NS]
        cor = [res[n][f"cor{f}"] for n in NS]
        cb = [res[n][f"corB{f}"] for n in NS]
        s_cor = slope(NS[2:], cor[2:])
        td = f * tau
        # 修正理论噪声用观测分布 p 与 x 估计
        x = ETA0 * rho * f
        p_obs_f = rho * np.exp(-x)
        p_obs_f = p_obs_f / p_obs_f.sum()
        sigma_c = theory_tvd_par(p_obs_f, n_det_eff, f)
        ratio = cor[-1] / sigma_c
        k5_ratios.append(ratio)
        ymax_f = max(res[n][f"ymax{f}"] for n in NS[2:])
        print(f"K5 f={f:.0f}tau: raw末档={raw[-1]:.6f} 末两档比={raw[-1]/raw[-2]:.3f} (<1.5) "
              f"末档/噪声={raw[-1]/sigma0:.2f} (>3) 高档ymax={ymax_f:.4f} (<1/e) "
              f"cor斜率(高档)={s_cor:.4f} (-0.5+/-0.2) cor末档={cor[-1]:.6f} (<0.05) "
              f"cor/修正噪声={ratio:.3f} (0.7 至 1.6) corB末档={cb[-1]:.6f}")
        k5_ok = k5_ok and (raw[-1] / raw[-2] < 1.5) and (raw[-1] > 3.0 * sigma0) and \
                (ymax_f < 1.0 / np.e) and (abs(s_cor + 0.5) <= 0.2) and (cor[-1] < 0.05) and \
                (0.7 <= ratio <= 1.6)

    # K6 联合
    rawJ = [res[n]["rawJ"] for n in NS]
    corJ = [res[n]["corJ"] for n in NS]
    nopJ = [res[n]["noplaneJ"] for n in NS]
    cbJ = [res[n]["corBJ"] for n in NS]
    ymaxJ = max(res[n]["ymaxJ"] for n in NS[2:])
    print(f"K6 联合: raw末档={rawJ[-1]:.6f} (>0.08), cor末档={corJ[-1]:.6f} (<0.12), "
          f"raw/cor={rawJ[-1]/max(corJ[-1],1e-12):.2f} (>2), 缺平场末档={nopJ[-1]:.6f} (>0.05), 高档ymax={ymaxJ:.4f}")
    k6_ok = (rawJ[-1] > 0.08) and (corJ[-1] < 0.12) and (rawJ[-1] / max(corJ[-1], 1e-12) > 2.0) and \
            (nopJ[-1] > 0.05) and (ymaxJ < 1.0 / np.e)

    # K7 恒真对照
    k7_ok = (abs(cbJ[-1] - dist) < 0.05) and (dist > 0.1)
    print(f"K7 恒真对照: 联合修正对构造剖面末档={cbJ[-1]:.6f} vs Delta={dist:.6f} (差 {abs(cbJ[-1]-dist):.6f}, <0.05)")

    # K8 类型误判（解析率层，f=112）
    f8 = 112.0
    x8 = ETA0 * rho * f8
    p_par = rho * np.exp(-x8)
    p_par = p_par / p_par.sum()
    y8 = ETA0 * rho * np.exp(-x8) * f8
    x_hat8 = -lambertw(-y8, 0).real
    corr_par = x_hat8 / f8
    corr_par = corr_par / corr_par.sum()
    wrong_np = p_par / (1.0 - y8)
    wrong_np = wrong_np / wrong_np.sum()
    tv8_correct = tv(corr_par, rho)
    tv8_wrong = tv(wrong_np, rho)
    # 非瘫痪数据套瘫痪反解
    p_np = rho / (1.0 + x8)
    p_np = p_np / p_np.sum()
    y8_np = (ETA0 * rho / (1.0 + x8)) * f8
    y8_np_max = float(y8_np.max())
    np_wrong_ok = y8_np_max < 1.0 / np.e
    print(f"K8 f=112: 瘫痪正确反解TVD={tv8_correct:.6f} (<0.005), 错套非瘫痪TVD={tv8_wrong:.6f} (>0.02); "
          f"非瘫痪错套瘫痪 y_max={y8_np_max:.4f} (<1/e? {np_wrong_ok})")
    k8_ok = (tv8_correct < 0.005) and (tv8_wrong > 0.02) and (not np_wrong_ok)

    # ---------------- 判定 ----------------
    print("=" * 78)
    K1 = mono_e and (tv_e_un[-1] > 0.05) and (max(tv_e_cor) < 0.03) and (tv_e_un[-1] - tv_e_cor[-1] > 0.05)
    K2 = (diff_obs < 1e-12) and (tv_rho_alt > 0.03) and (tv_wrong_uniform > 0.03)
    K3 = mono_d and (max_pred_diff < 0.015) and (max(tv_d_cor) < 0.03) and (cut_d > 0.6)
    K4 = (max_ana_diff < 1e-12) and (rel_dm < 0.02)
    K5 = k5_ok
    K6 = k6_ok
    K7 = k7_ok
    K8 = k8_ok
    verdict = [("K1", K1), ("K2", K2), ("K3", K3), ("K4", K4),
               ("K5", K5), ("K6", K6), ("K7", K7), ("K8", K8)]
    print("判据：" + "  ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in verdict))
    print(f"合计 {sum(v for _, v in verdict)}/{len(verdict)}")

    # ---------------- 图 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.4))
    ax = axes[0, 0]
    ax.plot(A_LIST, tv_e_un, "s-", label="未修正")
    ax.plot(A_LIST, tv_e_cor, "o-", label="平场修正")
    ax.set_xlabel("效率不均匀幅度 a")
    ax.set_ylabel("TVD（vs 份额）")
    ax.set_title("K1 三维逐站效率不均匀与平场修正")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(DELTA_LIST, tv_d_un, "s-", label="未扣除")
    ax.plot(DELTA_LIST, tv_d_cor, "o-", label="扣暗计数")
    ax.plot(DELTA_LIST, tv_d_pred, "k--", alpha=0.6, label="解析 delta*TVD(u,rho)")
    ax.set_xlabel("暗计数比例 delta")
    ax.set_ylabel("TVD（vs 份额）")
    ax.set_title("K3 三维暗计数本底偏置与扣除")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for f in TAU_D_FACTORS:
        ax.loglog(NS, [res[n][f"raw{f}"] for n in NS], "s--", alpha=0.7, label=f"f={f:.0f} 未修正")
        ax.loglog(NS, [res[n][f"cor{f}"] for n in NS], "o-", label=f"f={f:.0f} 修正后")
    ax.loglog(NS, [res[n]["rawJ"] for n in NS], "^:", alpha=0.7, label="联合未修正")
    ax.loglog(NS, [res[n]["corJ"] for n in NS], "D-", label="联合修正后")
    ax.set_xlabel("样本数 n")
    ax.set_ylabel("TVD（vs 份额）")
    ax.set_title("K5/K6 三维瘫痪死时间与联合标定")
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    labels = [f"f={f:.0f} 未修正" for f in TAU_D_FACTORS] + ["联合未修正", "联合修正", "缺平场"]
    vals = [res[NS[-1]][f"raw{f}"] for f in TAU_D_FACTORS] + [rawJ[-1], corJ[-1], nopJ[-1]]
    ax.bar(labels, vals, color=["#d95f02", "#e7298a", "#7570b3", "#1b9e77", "#66a61e"])
    ax.set_ylabel("末档 TVD")
    ax.set_title("K5/K6 末档对照")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=7)
    plt.setp(ax.get_xticklabels(), rotation=20, fontsize=7)

    fig.tight_layout()
    fig.savefig("images/p2212_3d_real_detector_end_to_end.png", dpi=140)
    print(f"图已存 images/p2212_3d_real_detector_end_to_end.png，用时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
