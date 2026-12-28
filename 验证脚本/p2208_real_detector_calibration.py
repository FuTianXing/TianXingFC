# -*- coding: utf-8 -*-
r"""
p2208_real_detector_calibration.py

[第2208号 P3-12真实探测器装置标定续轮] 逐站效率不均匀、暗计数本底与
瘫痪型死时间的联合反解

承接第 2000 号（P3-12 J4）装置标定：该轮覆盖均匀效率、全局/逐站非瘫痪
死时间，并把「效率均匀」「非瘫痪死时间」明确列为模型设定。本轮把真实
探测器常见的三类未覆盖效应接进装置响应层，并给出联合反解与可辨识性边界。

判据（先立，再实现）
--------------------
R1 逐站效率平场修正可逆：eta_j(a)=1-a/2+(a/2)tanh((j-JC)/4)，
    a in {0,0.25,0.45,0.6}，无死时间无暗计数。未修正 TVD 随 a 单调上升、
    对 a 斜率 >0.1；已知平场修正后各档 TVD <0.008，末档消偏 >0.9。
R2 未知效率与份额不可辨识：a=0.45 下构造替代份额 rho_alt ∝ rho*eta^alpha
    与效率 eta_alt ∝ eta^(1-alpha)（alpha=0.6），二者观测分布与真实观测
    分布最大差 <1e-12，但份额 TVD(rho,rho_alt) >0.03；误把效率当均匀的
    观测 TVD >0.03。故无平场标定不能唯一恢复份额。
R3 暗计数偏置与扣除可逆：eta=0.5，d in {0,1e-5,2e-5,4e-5,8e-5}。
    未扣 TVD 随 d 单调上升，并与解析 delta*TVD(u,rho) 最大差 <0.005；
    扣除后各档 TVD <0.008，末档消偏 >0.9。
R4 暗计数容许上限解析对表：TVD(delta)=delta*TVD(u,rho)（delta=L*d/(eta*lambda+L*d)）
    在 delta in [0,0.2] 网格与数值最大差 <1e-12；TVD 阈值 0.02 的解析
    delta_max 与数值扫描交点相对差 <2%，给出 d_max 读数。
R5 全局瘫痪型死时间无偏：eta=0.5，无暗计数，tau_d in {0,0.5,1,2}。
    逐事件全局瘫痪模拟：归一化站频率 TVD 各档 <0.008、对 tau_d 斜率
    |s|<0.02；总观测率相对 R*exp(-R*tau_d) 偏差 <0.02。
R6 逐站瘫痪型偏置与 Lambert W 反解可逆：eta=1，lambda=1，
    tau_d in {0,0.5,1,1.5,2}，逐站瘫痪率 r_j=rho_j*exp(-rho_j*tau_d)。
    未修正 TVD 单调上升、末档 >0.02；以 y_j=r_j*tau_d 的 Lambert W 主支
    x_j=-W_0(-y_j) 反解后各档 TVD <0.008、末档消偏 >0.9；记录 y_max<1/e 余量。
R7 死时间类型误判与类型判别：lambda=4.0，tau_d=1，x_max=0.604。
    瘫痪数据用非瘫痪反解：正确反解 TVD <0.008，错套非瘫痪 >0.02；
    非瘫痪数据用瘫痪反解：正确反解 <0.008，错套瘫痪残差 >0.015 或
    max(y)>1/e 判无实解（类型不匹配）。
R8 联合真实探测器标定：同时逐站效率不均匀（a=0.45）、均匀暗计数
    （d=4e-5）与逐站瘫痪死时间（lambda=1,tau_d=2）。未修正 TVD >0.05；
    已知平场 eta_j、d、tau_d 的联合反解（Lambert W 解 s_j，扣 d，除 eta_j）
    后 TVD <0.008、消偏 >0.9；缺平场标定（把 eta 当 1 均匀）对照 TVD >0.03。

模型：L=256 站，份额 rho 取第 2000 号同族束缚模基态概率；每档按模型观测
分布做多项抽样，总探测事件数 N_DET=1e6（R5 逐事件模拟用 5e5 探测事件）。
反解所需 eta_j、d、tau_d、lambda 属装置标定量，不是事后拟合。

确定性种子 20261229。图存 images/p2208_real_detector_calibration.png。
"""
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import lambertw

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

L = 256
JC = L // 2
KAPPA = 1.0
K = 0.01
SEED = 20261229
N_DET = 1000000
LAM = 1.0
TOL = 0.008
A_LIST = [0.0, 0.25, 0.45, 0.6]
D_LIST = [0.0, 1e-5, 2e-5, 4e-5, 8e-5]
TAU_P = [0.0, 0.5, 1.0, 1.5, 2.0]
TAU_G = [0.0, 0.5, 1.0, 2.0]


def build_rho():
    j = np.arange(L)
    d = j - JC
    d = np.where(d > L / 2, d - L, d)
    V = 0.5 * K * d ** 2
    H = np.diag(V + 2.0 * KAPPA)
    H += np.diag(-KAPPA * np.ones(L - 1), 1) + np.diag(-KAPPA * np.ones(L - 1), -1)
    H[0, L - 1] = -KAPPA
    H[L - 1, 0] = -KAPPA
    E, Phi = np.linalg.eigh(H)
    rho = Phi[:, 0] ** 2
    return rho / rho.sum()


def tv(p, q):
    return float(0.5 * np.abs(p - q).sum())


def slope(xs, ys):
    return float(np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 1)[0])


def eff_profile(a):
    j = np.arange(L)
    return 1.0 - a / 2.0 + (a / 2.0) * np.tanh((j - JC) / 4.0)


def sample_freq(rng, p):
    n = rng.multinomial(N_DET, p)
    return n.astype(float) / n.sum()


def invert_paralyzable(r_obs, tau_d):
    """逐站瘫痪反解：y=r*tau_d, x=-W_0(-y), s=x/tau_d。返回 (s, ymax, ok)."""
    if tau_d <= 0:
        return r_obs.copy(), 0.0, True
    y = r_obs * tau_d
    ymax = float(y.max())
    if ymax >= 1.0 / np.e:
        return None, ymax, False
    x = -lambertw(-y, 0).real
    return x / tau_d, ymax, True


def invert_nonparalyzable(r_obs, tau_d):
    if tau_d <= 0:
        return r_obs.copy()
    return r_obs / (1.0 - r_obs * tau_d)


def global_paralyzable_rate(rng, rho, R, tau_d, n_ev):
    """逐事件全局瘫痪死时间：每个到达都更新 t_last，间隔 > tau_d 才记录。"""
    gaps = rng.exponential(1.0 / R, size=n_ev)
    times = np.cumsum(gaps)
    sites = rng.choice(L, size=n_ev, p=rho)
    keep = np.zeros(n_ev, dtype=bool)
    t_last = -np.inf
    for i in range(n_ev):
        if times[i] - t_last > tau_d:
            keep[i] = True
        t_last = times[i]
    t_obs = float(times[-1])
    rate = float(keep.sum()) / t_obs
    n = np.bincount(sites[keep], minlength=L).astype(float)
    return rate, n / n.sum()


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rho = build_rho()
    u = np.ones(L) / L
    print("=" * 78)
    print("第2208号 P3-12真实探测器装置标定续轮：逐站效率、暗计数、瘫痪型死时间")
    print("=" * 78)
    print(f"L={L}, rho_max={rho.max():.6f}, 支撑(>1e-4)={int((rho > 1e-4).sum())}, N_DET={N_DET}")

    # ---------------- R1：逐站效率不均匀与平场修正 ----------------
    print("-" * 78)
    tv_eff_un, tv_eff_corr = [], []
    for a in A_LIST:
        eta = eff_profile(a)
        p = rho * eta
        p = p / p.sum()
        freq = sample_freq(rng, p)
        corr = freq / eta
        corr = corr / corr.sum()
        tv_eff_un.append(tv(freq, rho))
        tv_eff_corr.append(tv(corr, rho))
        print(f"R1 a={a:>4.2f}  eta范围=[{eta.min():.3f},{eta.max():.3f}]  "
              f"未修正TVD={tv_eff_un[-1]:.6f}  修正TVD={tv_eff_corr[-1]:.6f}")
    s_eff = slope(A_LIST, tv_eff_un)
    mono_eff = all(tv_eff_un[i] < tv_eff_un[i + 1] for i in range(len(tv_eff_un) - 1))
    cut_eff = 1.0 - tv_eff_corr[-1] / max(tv_eff_un[-1], 1e-12)
    print(f"R1 未修正单调={mono_eff}, 对a斜率={s_eff:.4f} (>0.1), "
          f"修正max={max(tv_eff_corr):.6f} (<{TOL}), 末档消偏={cut_eff:.4f} (>0.9)")

    # ---------------- R2：未知效率与份额不可辨识 ----------------
    print("-" * 78)
    a2 = 0.45
    eta2 = eff_profile(a2)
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
    print(f"R2 alpha={alpha}: 观测分布最大差={diff_obs:.3e} (<1e-12), "
          f"份额TVD(rho,rho_alt)={tv_rho_alt:.6f} (>0.03), 误当均匀TVD={tv_wrong_uniform:.6f} (>0.03)")

    # ---------------- R3：暗计数偏置与扣除 ----------------
    print("-" * 78)
    eta_d = 0.5
    tv_dark_un, tv_dark_corr, tv_dark_pred = [], [], []
    C_u_rho = tv(u, rho)
    for d in D_LIST:
        p = eta_d * rho + d
        p = p / p.sum()
        delta = L * d / (eta_d * LAM + L * d)
        pred = delta * C_u_rho
        freq = sample_freq(rng, p)
        corr = (freq - delta / L) / (1.0 - delta)
        corr = np.clip(corr, 0.0, None)
        corr = corr / corr.sum()
        tv_dark_un.append(tv(freq, rho))
        tv_dark_corr.append(tv(corr, rho))
        tv_dark_pred.append(pred)
        print(f"R3 d={d:.1e}  delta={delta:.6f}  未扣TVD={tv_dark_un[-1]:.6f}  "
              f"解析={pred:.6f}  扣除TVD={tv_dark_corr[-1]:.6f}")
    mono_dark = all(tv_dark_un[i] < tv_dark_un[i + 1] for i in range(len(tv_dark_un) - 1))
    max_pred_diff = max(abs(tv_dark_un[i] - tv_dark_pred[i]) for i in range(len(D_LIST)))
    cut_dark = 1.0 - tv_dark_corr[-1] / max(tv_dark_un[-1], 1e-12)
    print(f"R3 未扣单调={mono_dark}, 与解析最大差={max_pred_diff:.6f} (<0.005), "
          f"扣除max={max(tv_dark_corr):.6f} (<{TOL}), 末档消偏={cut_dark:.4f} (>0.9)")

    # ---------------- R4：暗计数容许上限解析对表 ----------------
    print("-" * 78)
    deltas = np.linspace(0.0, 0.2, 2001)
    tv_grid = np.array([tv((1.0 - de) * rho + de * u, rho) for de in deltas])
    tv_ana = deltas * C_u_rho
    max_ana_diff = float(np.max(np.abs(tv_grid - tv_ana)))
    delta_max_ana = 0.02 / C_u_rho
    # 数值扫描找阈值交点（线性插值）
    idx = np.where(tv_grid >= 0.02)[0]
    if len(idx) > 0 and idx[0] > 0:
        i0 = idx[0]
        delta_max_num = float(deltas[i0 - 1] + (0.02 - tv_grid[i0 - 1]) /
                              (tv_grid[i0] - tv_grid[i0 - 1]) * (deltas[i0] - deltas[i0 - 1]))
    else:
        delta_max_num = float("nan")
    rel_dm = abs(delta_max_num - delta_max_ana) / delta_max_ana
    d_max = eta_d * LAM * delta_max_ana / (L * (1.0 - delta_max_ana))
    print(f"R4 TVD(delta)与解析最大差={max_ana_diff:.3e} (<1e-12), "
          f"delta_max解析={delta_max_ana:.6f}, 数值={delta_max_num:.6f}, 相对差={rel_dm:.4e} (<0.02)")
    print(f"R4 eta=0.5,lambda=1 时 d_max={d_max:.3e}（每站暗计数率）")

    # ---------------- R5：全局瘫痪型死时间无偏与率公式 ----------------
    print("-" * 78)
    eta_g = 0.5
    R = eta_g * LAM
    tv_g, rate_g, pred_g = [], [], []
    n_ev_g = 500000
    for tau_d in TAU_G:
        rate, freq = global_paralyzable_rate(rng, rho, R, tau_d, n_ev_g)
        tv_g.append(tv(freq, rho))
        rate_g.append(rate)
        pred_g.append(R * np.exp(-R * tau_d))
        print(f"R5 tau_d={tau_d:>4.1f}  TVD={tv_g[-1]:.6f}  观测率={rate:.5f}  "
              f"预测={pred_g[-1]:.5f}")
    s_g = slope(TAU_G, tv_g)
    rate_dev_g = max(abs(rate_g[i] - pred_g[i]) / pred_g[i] for i in range(len(TAU_G)))
    print(f"R5 TVD max={max(tv_g):.6f} (<{TOL}), 对tau_d斜率={s_g:.5f} (|s|<0.02), "
          f"总率最大相对偏差={rate_dev_g:.5f} (<0.02)")

    # ---------------- R6：逐站瘫痪型偏置与 Lambert W 反解 ----------------
    print("-" * 78)
    tv_p_un, tv_p_corr, ymax_p = [], [], []
    for tau_d in TAU_P:
        s_true = rho.copy()
        r_true = s_true * np.exp(-s_true * tau_d)
        R_obs = float(r_true.sum())
        p = r_true / R_obs
        freq = sample_freq(rng, p)
        r_obs = freq * R_obs
        tv_p_un.append(tv(freq, rho))
        if tau_d == 0:
            corr = freq
            ymax_p.append(0.0)
        else:
            s_hat, ymax, ok = invert_paralyzable(r_obs, tau_d)
            if not ok:
                corr = np.ones(L) / L
            else:
                corr = s_hat / s_hat.sum()
            ymax_p.append(ymax)
        tv_p_corr.append(tv(corr, rho))
        print(f"R6 tau_d={tau_d:>4.1f}  x_max={rho.max()*tau_d:.4f}  y_max={ymax_p[-1]:.4f}  "
              f"未修正TVD={tv_p_un[-1]:.6f}  修正TVD={tv_p_corr[-1]:.6f}")
    mono_p = all(tv_p_un[i] < tv_p_un[i + 1] for i in range(len(tv_p_un) - 1))
    cut_p = 1.0 - tv_p_corr[-1] / max(tv_p_un[-1], 1e-12)
    safe_y = max(ymax_p) < 1.0 / np.e
    print(f"R6 未修正单调={mono_p}, 末档={tv_p_un[-1]:.6f} (>0.02), "
          f"修正max={max(tv_p_corr):.6f} (<{TOL}), 末档消偏={cut_p:.4f} (>0.9), "
          f"y_max<1/e={safe_y}")

    # ---------------- R7：死时间类型误判与类型判别 ----------------
    print("-" * 78)
    lam7 = 4.0
    tau7 = 1.0
    # 瘫痪型数据
    s7 = lam7 * rho
    r7_par = s7 * np.exp(-s7 * tau7)
    R7_par = float(r7_par.sum())
    freq7_par = sample_freq(rng, r7_par / R7_par)
    r7_par_obs = freq7_par * R7_par
    s7_par_corr, ymax7_par, ok7_par = invert_paralyzable(r7_par_obs, tau7)
    corr7_par = s7_par_corr / s7_par_corr.sum() if ok7_par else np.ones(L) / L
    wrong7_np = invert_nonparalyzable(r7_par_obs, tau7)
    wrong7_np = wrong7_np / wrong7_np.sum()
    tv7_par_correct = tv(corr7_par, rho)
    tv7_par_wrong = tv(wrong7_np, rho)
    # 非瘫痪型数据
    r7_np = s7 / (1.0 + s7 * tau7)
    R7_np = float(r7_np.sum())
    freq7_np = sample_freq(rng, r7_np / R7_np)
    r7_np_obs = freq7_np * R7_np
    corr7_np_true = invert_nonparalyzable(r7_np_obs, tau7)
    corr7_np_true = corr7_np_true / corr7_np_true.sum()
    tv7_np_correct = tv(corr7_np_true, rho)
    y7_np = r7_np_obs * tau7
    ymax7_np = float(y7_np.max())
    ok7_np_wrong = ymax7_np < 1.0 / np.e
    if ok7_np_wrong:
        s7_np_wrong, _, _ = invert_paralyzable(r7_np_obs, tau7)
        corr7_np_wrong = s7_np_wrong / s7_np_wrong.sum()
        tv7_np_wrong = tv(corr7_np_wrong, rho)
    else:
        tv7_np_wrong = float("nan")
    print(f"R7 lambda={lam7}, tau_d={tau7}, x_max={s7.max()*tau7:.4f}")
    print(f"R7 瘫痪数据: 正确反解TVD={tv7_par_correct:.6f} (<{TOL}), "
          f"错套非瘫痪TVD={tv7_par_wrong:.6f} (>0.02), y_max={ymax7_par:.4f}")
    print(f"R7 非瘫痪数据: 正确反解TVD={tv7_np_correct:.6f} (<{TOL}), "
          f"错套瘫痪 y_max={ymax7_np:.4f} (<1/e? {ok7_np_wrong}), 错套TVD={tv7_np_wrong:.6f}")

    # ---------------- R8：联合真实探测器标定 ----------------
    print("-" * 78)
    a8 = 0.45
    d8 = 4e-5
    tau8 = 2.0
    eta8 = eff_profile(a8)
    s8 = eta8 * LAM * rho + d8
    r8 = s8 * np.exp(-s8 * tau8)
    R8 = float(r8.sum())
    freq8 = sample_freq(rng, r8 / R8)
    r8_obs = freq8 * R8
    tv8_un = tv(freq8, rho)
    s8_hat, ymax8, ok8 = invert_paralyzable(r8_obs, tau8)
    if ok8:
        rho8_hat = (s8_hat - d8) / eta8
        rho8_hat = np.clip(rho8_hat, 0.0, None)
        rho8_hat = rho8_hat / rho8_hat.sum()
    else:
        rho8_hat = np.ones(L) / L
    tv8_joint = tv(rho8_hat, rho)
    # 缺平场标定：把 eta 当 1 均匀
    if ok8:
        rho8_noplane = (s8_hat - d8)
        rho8_noplane = np.clip(rho8_noplane, 0.0, None)
        rho8_noplane = rho8_noplane / rho8_noplane.sum()
    else:
        rho8_noplane = np.ones(L) / L
    tv8_noplane = tv(rho8_noplane, rho)
    cut8 = 1.0 - tv8_joint / max(tv8_un, 1e-12)
    print(f"R8 a={a8}, d={d8:.1e}, tau_d={tau8}, x_max={s8.max()*tau8:.4f}, "
          f"y_max={ymax8:.4f}, 反解可解={ok8}")
    print(f"R8 未修正TVD={tv8_un:.6f} (>0.05), 联合修正TVD={tv8_joint:.6f} (<{TOL}), "
          f"消偏={cut8:.4f} (>0.9), 缺平场TVD={tv8_noplane:.6f} (>0.03)")

    # ---------------- 判定 ----------------
    print("=" * 78)
    R1 = mono_eff and (s_eff > 0.1) and (max(tv_eff_corr) < TOL) and (cut_eff > 0.9)
    R2 = (diff_obs < 1e-12) and (tv_rho_alt > 0.03) and (tv_wrong_uniform > 0.03)
    R3 = mono_dark and (max_pred_diff < 0.005) and (max(tv_dark_corr) < TOL) and (cut_dark > 0.9)
    R4 = (max_ana_diff < 1e-12) and (rel_dm < 0.02)
    R5 = (max(tv_g) < TOL) and (abs(s_g) < 0.02) and (rate_dev_g < 0.02)
    R6 = mono_p and (tv_p_un[-1] > 0.02) and (max(tv_p_corr) < TOL) and (cut_p > 0.9) and safe_y
    R7 = (tv7_par_correct < TOL) and (tv7_par_wrong > 0.02) and (tv7_np_correct < TOL) and \
         ((not ok7_np_wrong) or (tv7_np_wrong > 0.015))
    R8 = (tv8_un > 0.05) and (tv8_joint < TOL) and (cut8 > 0.9) and (tv8_noplane > 0.03) and ok8
    verdict = [("R1", R1), ("R2", R2), ("R3", R3), ("R4", R4),
               ("R5", R5), ("R6", R6), ("R7", R7), ("R8", R8)]
    print("判据：" + "  ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in verdict))
    print(f"合计 {sum(v for _, v in verdict)}/{len(verdict)}")

    # ---------------- 图 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.4))
    ax = axes[0, 0]
    ax.plot(A_LIST, tv_eff_un, "s-", label="未修正")
    ax.plot(A_LIST, tv_eff_corr, "o-", label="平场修正")
    ax.axhline(TOL, color="gray", ls=":")
    ax.set_xlabel("效率不均匀幅度 a")
    ax.set_ylabel("TVD（vs 份额）")
    ax.set_title("R1 逐站效率不均匀与平场修正")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ds = np.array(D_LIST)
    ax.plot(ds, tv_dark_un, "s-", label="未扣除")
    ax.plot(ds, tv_dark_corr, "o-", label="扣暗计数")
    ax.plot(ds, tv_dark_pred, "k--", alpha=0.6, label="解析 delta*TVD(u,rho)")
    ax.axhline(TOL, color="gray", ls=":")
    ax.set_xlabel("每站暗计数率 d")
    ax.set_ylabel("TVD（vs 份额）")
    ax.set_title("R3 暗计数本底偏置与扣除")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(TAU_P, tv_p_un, "^-", label="未修正")
    ax.plot(TAU_P, tv_p_corr, "o-", label="Lambert W 反解")
    ax.axhline(TOL, color="gray", ls=":")
    ax.set_xlabel("逐站瘫痪死时间 tau_d")
    ax.set_ylabel("TVD（vs 份额）")
    ax.set_title("R6 逐站瘫痪型死时间与反解")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    labels = ["未修正", "联合修正", "缺平场"]
    vals = [tv8_un, tv8_joint, tv8_noplane]
    ax.bar(labels, vals, color=["#d95f02", "#1b9e77", "#7570b3"])
    ax.axhline(TOL, color="gray", ls=":")
    ax.set_ylabel("TVD（vs 份额）")
    ax.set_title("R8 联合标定：平场+暗计数+瘫痪死时间")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig("images/p2208_real_detector_calibration.png", dpi=140)
    print(f"图已存 images/p2208_real_detector_calibration.png，用时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
