#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1001 号：畴壁稀有性的宇宙学定量（P1-28）。

判据 W1 至 W7。判据设计见
内部草稿/判据设计-畴壁稀有性的宇宙学定量：渗流阈值、塌缩时标与势垒窗口（第1001号）.md

运行：在工作区根目录执行 python 验证脚本/p1001_domainwall_rarity.py
输出：终端读数 + 验证脚本/图-第1001号-畴壁稀有性.png
"""
import os

import numpy as np
from scipy import ndimage
from scipy.integrate import quad
from scipy.optimize import minimize

# ---------------- 物理常量（GeV 单位制，自然单位 c = hbar = k_B = 1） ----------------
M_PL = 1.220910e19
G_N = 1.0 / M_PL ** 2
SEC_TO_INVGEV = 1.519267e24
T_C = 6.5                      # GeV，第 995 号的相变温度
XI_C = 1.0 / T_C               # 平衡关联长度，GeV^-1
T_BBN_S = 1.0
T_EQ_S = 1.5e12
T_0_S = 4.354e17
OMEGA_MAX = 0.1                # 壁能量密度占临界密度上限
G_STAR = 100.0

RESULTS = []


def record(tag, text):
    RESULTS.append((tag, text))
    print(f"[{tag}] {text}")


def rho_crit(t_s, radiation=True):
    """临界密度 GeV^4。辐射期 H = 1/(2t)，今天 H = 1/t。"""
    t = t_s * SEC_TO_INVGEV
    h = 0.5 / t if radiation else 1.0 / t
    return 3.0 * h ** 2 / (8.0 * np.pi * G_N)


def sigma_max(t_s, radiation=True):
    """壁网络 rho_w = sigma/t 不超临界密度的 OMEGA_MAX 倍，解出的 sigma 上界 GeV^3。"""
    return OMEGA_MAX * rho_crit(t_s, radiation) * (t_s * SEC_TO_INVGEV)


# ---------------- W1 张力重标定一致性 ----------------
def wall_energy(lam, v, n=2001, half=20.0):
    """一维双井壁的能量泛函极小化，返回数值张力与剖面。"""
    w = 1.0 / (v * np.sqrt(2.0 * lam))
    x = np.linspace(-half * w, half * w, n)
    dx = x[1] - x[0]
    phi0 = v * np.tanh(x / w)

    def energy(p):
        dphi = np.gradient(p, dx)
        dens = 0.5 * dphi ** 2 + lam * (p ** 2 - v ** 2) ** 2
        return np.sum(dens) * dx

    res = minimize(energy, phi0, method="L-BFGS-B",
                   options={"maxiter": 40000, "ftol": 1e-16, "gtol": 1e-12})
    return res.x, x, energy(res.x)


def crit_w1():
    lam_theta, f = 0.5, 2.0
    sigma_theta = (4.0 / 3.0) * np.sqrt(2.0 * lam_theta) * f
    lam_phi, v = lam_theta / f ** 4, f
    sigma_phi = (4.0 / 3.0) * np.sqrt(2.0 * lam_phi) * v ** 3
    rel_rescale = abs(sigma_theta - sigma_phi) / sigma_theta

    lam_num, v_num = 0.5, 1.0
    prof, x, e_num = wall_energy(lam_num, v_num)
    sigma_ana = (4.0 / 3.0) * np.sqrt(2.0 * lam_num) * v_num ** 3
    rel_relax = abs(e_num - sigma_ana) / sigma_ana

    w_num = 1.0 / (v_num * np.sqrt(2.0 * lam_num))
    x_mid = x[len(x) // 2 - 200: len(x) // 2 + 200]
    prof_mid = prof[len(prof) // 2 - 200: len(prof) // 2 + 200]
    dev_prof = np.max(np.abs(prof_mid - v_num * np.tanh(x_mid / w_num)))

    ok = rel_rescale < 1e-12 and rel_relax < 1e-3
    record("W1", f"重标定相对差 {rel_rescale:.2e}；弛豫张力 {e_num:.9f} 对解析 "
                 f"{sigma_ana:.9f}，相对差 {rel_relax:.2e}；剖面偏差 {dev_prof:.2e} → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok, dict(sigma_theta=sigma_theta, rel_relax=rel_relax)


# ---------------- W2 渗流阈值 ----------------
def grf(L, xi, rng):
    f = rng.standard_normal((L, L, L))
    if xi > 0:
        f = ndimage.gaussian_filter(f, sigma=xi, mode="wrap")
    return (f - f.mean()) / f.std()


def percolates(mask):
    """有限箱跨面判定：同一连通分支同时触到某一方向的两个对面即为渗流。"""
    lab, n = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, 1))
    if n == 0:
        return False
    for ax in range(3):
        lo = set(np.unique(np.take(lab, 0, axis=ax))) - {0}
        hi = set(np.unique(np.take(lab, lab.shape[ax] - 1, axis=ax))) - {0}
        if lo & hi:
            return True
    return False


def percolation_curve(xi, qs, n_real, L, rng):
    """配对采样：同一实现上扫全部阈值，跨 q 的涨落因此不混入曲线。"""
    probs = np.zeros(len(qs))
    alphas = np.zeros(len(qs))
    for _ in range(n_real):
        f = grf(L, xi, rng)
        for i, q in enumerate(qs):
            mask = f < np.quantile(f, q)
            probs[i] += percolates(mask)
            alphas[i] += wall_alpha(mask, xi)
    return probs / n_real, alphas / n_real


def crossing(qs, probs, level=0.5):
    for i in range(len(qs) - 1):
        if (probs[i] - level) * (probs[i + 1] - level) <= 0 and probs[i] != probs[i + 1]:
            return qs[i] + (level - probs[i]) * (qs[i + 1] - qs[i]) / (probs[i + 1] - probs[i])
    return float("nan")


def crit_w2():
    qs = np.linspace(0.05, 0.45, 21)
    n_real = 16
    runs = {}
    for L in (40, 64):
        for xi in (0.0, 3.0, 6.0):
            if L == 64 and xi == 0.0:
                continue
            rng = np.random.default_rng(20261028 + int(xi * 10) + L)
            runs[(L, xi)] = percolation_curve(xi, qs, n_real, L, rng)

    qc = {k: crossing(qs, v[0]) for k, v in runs.items()}
    main_ok = 0.10 < qc[(64, 3.0)] < 0.40
    size_ok = abs(qc[(64, 3.0)] - qc[(40, 3.0)]) < 0.03
    un_ok = abs(qc[(40, 0.0)] - 0.3116) < 0.03
    scale_ok = abs(qc[(64, 6.0)] - qc[(64, 3.0)]) < 0.03
    below_ok = qc[(64, 3.0)] < qc[(40, 0.0)] and qc[(64, 6.0)] < qc[(40, 0.0)]
    ok = main_ok and size_ok and un_ok and scale_ok and below_ok
    record("W2", f"q_c(L=64,ξ=3) = {qc[(64, 3.0)]:.4f}（期望 0.10 至 0.40）；箱长 "
                 f"L=40 给 {qc[(40, 3.0)]:.4f}；不相关对照 {qc[(40, 0.0)]:.4f}（格点 0.3116）；"
                 f"ξ=6 给 {qc[(64, 6.0)]:.4f}（与 ξ=3 应一致）→ {'PASS' if ok else 'FAIL'}")
    return ok, qc, qs, runs


# ---------------- W3 壁面密度 ----------------
def wall_alpha(mask, xi):
    L = mask.shape[0]
    nb = 0
    for ax in range(3):
        nb += np.count_nonzero(mask != np.roll(mask, 1, axis=ax))
    return nb * xi / L ** 3


def crit_w3(qs, runs, qc):
    _, a3 = runs[(64, 3.0)]
    _, a6 = runs[(64, 6.0)]
    mono = np.all(np.diff(a3) > 0) and np.all(np.diff(a6) > 0)
    amp_ok = 0.5 < a3[-1] < 10.0
    a_at_qc = np.interp(qc[(64, 3.0)], qs, a3)
    ratio = a_at_qc / a3[-1]
    drop_ok = 0.25 < ratio < 0.6
    ok = mono and amp_ok and drop_ok
    record("W3", f"α(q) 单调 {'成立' if mono else '不成立'}；α(0.5)|ξ=3 = {a3[-1]:.4f}；"
                 f"α(q_c)/α(0.5) = {ratio:.3f}（区间 0.25 至 0.6）→ {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- W4 宇宙学界 ----------------
def crit_w4():
    rungs = [("BBN", T_BBN_S, True), ("等密度", T_EQ_S, True), ("今天", T_0_S, False)]
    sig = [(name, sigma_max(t, rad)) for name, t, rad in rungs]
    mono = sig[0][1] > sig[1][1] > sig[2][1]
    s_today = sig[2][1]
    lam_nat, f_nat = 1.0, T_C
    sigma_nat = (4.0 / 3.0) * np.sqrt(2.0 * lam_nat) * f_nat ** 3
    ratio = sigma_nat / s_today
    w_nat = 1.0 / (f_nat * np.sqrt(2.0 * lam_nat))
    ok = mono and ratio > 1e8
    record("W4", "三档上界 " + "；".join(f"{n} {v:.3e} GeV^3" for n, v in sig) +
                 f"；自然赋值 σ = {sigma_nat:.2f} GeV^3，超今天界 {ratio:.2e} 倍；"
                 f"w/ξ_c = {w_nat / XI_C:.3f} → {'PASS' if ok else 'FAIL'}")
    return ok, sig, sigma_nat, s_today


# ---------------- W5 塌缩时标 ----------------
def crit_w5():
    val, err = quad(lambda u: 1.0 / np.sqrt(1.0 - u ** 4), 0.0, 1.0, epsabs=1e-14, epsrel=1e-14)
    analytic = 1.3110287771460598
    rel = abs(val - analytic) / analytic
    h_c = 1.645 * np.sqrt(G_STAR) * T_C ** 2 / M_PL
    ratio = analytic * XI_C * h_c
    ok = rel < 1e-6 and ratio < 1e-10
    record("W5", f"塌缩积分 {val:.12f} 对解析 {analytic:.12f}，相对差 {rel:.2e}；"
                 f"t_col/H^-1 = {ratio:.3e} → {'PASS' if ok else 'FAIL'}")
    return ok, val, ratio


# ---------------- W6 (b,f) 平面窗口 ----------------
def crit_w6(s_today):
    lams = np.logspace(-24, 12, 601)
    fs = np.logspace(-6, 19, 1201)
    LAM, F = np.meshgrid(lams, fs, indexing="ij")
    w = 1.0 / (F * np.sqrt(2.0 * LAM))
    sigma = (4.0 / 3.0) * np.sqrt(2.0 * LAM) * F ** 3
    thin = w < XI_C / 3.0
    allowed = sigma < s_today
    both = thin & allowed
    weak = LAM <= 1.0
    empty_weak = not np.any(both & weak)
    if np.any(both):
        f_max = F[both].max()
        lam_min = LAM[both].min()
    else:
        f_max, lam_min = float("nan"), float("nan")
    f_edge = np.sqrt(s_today / (4.0 * T_C))
    lam_edge = 9.0 * T_C ** 2 / (2.0 * f_edge ** 2)
    edge_ok = abs(f_max - f_edge) / f_edge < 0.15
    lam_ok = lam_min > 1e8 and abs(lam_min / lam_edge - 1.0) < 0.5
    ok = empty_weak and np.any(both) and edge_ok and lam_ok
    record("W6", f"交集点 {int(both.sum())} 个；λ≤1 一侧 {'空' if empty_weak else '非空'}；"
                 f"最大 f = {f_max:.3e} GeV 对解析边界 {f_edge:.3e}；最小 λ = {lam_min:.3e} 对解析 "
                 f"{lam_edge:.3e} → {'PASS' if ok else 'FAIL'}")
    return ok, dict(f_max=f_max, f_edge=f_edge, lam_min=lam_min, lam_edge=lam_edge,
                    n=int(both.sum()), empty_weak=empty_weak)


# ---------------- W7 区分力对照 ----------------
def crit_w7(qc, sig, sigma_nat, s_today):
    lam_t, f = 0.5, 2.0
    s_right = (4.0 / 3.0) * np.sqrt(2.0 * lam_t) * f
    s_wrong = np.sqrt(2.0 * lam_t) * f
    c1 = abs(s_right - s_wrong) / s_right
    delta_c = 1.0 - 2.0 * qc[(64, 3.0)]
    delta_c_wrong = 1.0 - 2.0 * 0.5
    c2 = abs(delta_c - delta_c_wrong)
    c3 = sig[0][1] / s_today
    ok = c1 > 0.2 and c2 > 0.2 and c3 > 1e10
    record("W7", f"去 4/3 因子差 {c1:.3f}；q_c 取 0.5 时 δ_c 由 {delta_c:.3f} 变 "
                 f"{delta_c_wrong:.3f}；改用 BBN 档放松 {c3:.2e} 倍 → {'PASS' if ok else 'FAIL'}")
    return ok, dict(c1=c1, delta_c=delta_c, delta_c_wrong=delta_c_wrong, c3=c3)


# ---------------- W8 畴尺寸鲁棒性 ----------------
def crit_w8(alpha_qc, sigma_nat):
    l_p = 1.0 / M_PL
    t_c_s, t_rec_s = 4.0e-8, 1.2e13
    gev_to_s = 6.582119e-25
    rho_rad = np.pi ** 2 * G_STAR * T_C ** 4 / 30.0
    scales = [("1/T_c", XI_C), ("10^2/T_c", 1e2 * XI_C),
              ("10^4/T_c", 1e4 * XI_C), ("10^7 l_P", 1e7 * l_p)]
    rows = []
    for name, xi in scales:
        omega = alpha_qc * sigma_nat / xi / rho_rad
        rows.append((name, xi, omega, t_c_s / omega))
    t_scaling_s = 3.0 / (32.0 * np.pi * G_N * sigma_nat) * gev_to_s
    latest = max([r[3] for r in rows] + [t_scaling_s])
    xi_for_rec = t_rec_s / t_c_s * alpha_qc * sigma_nat / rho_rad
    xi_for_rec_m = xi_for_rec * 1.97327e-16
    ok = latest < t_rec_s and xi_for_rec_m > 10.0
    detail = "；".join(f"{n} {t:.2e} s" for n, _, _, t in rows)
    record("W8", f"瞬态估计 {detail}；标度区估计 {t_scaling_s:.2e} s；较晚者 "
                 f"{latest:.2e} s 对复合 {t_rec_s:.1e} s；反解 ξ = {xi_for_rec_m:.1f} m → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok, dict(t_scaling_s=t_scaling_s, latest=latest, xi_for_rec_m=xi_for_rec_m,
                    rows=rows)


def plot(qs, runs, qc, s_today):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception as exc:  # pragma: no cover
        print(f"[图] 跳过绘图：{exc}")
        return

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    ax = axes[0]
    for key, label in (((40, 0.0), "不相关 ξ = 0"), ((64, 3.0), "ξ = 3"),
                       ((64, 6.0), "ξ = 6")):
        ax.plot(qs, runs[key][0], marker="o", ms=3.5, label=label)
    ax.axhline(0.5, color="gray", ls="--", lw=0.9)
    ax.axvline(qc[(64, 3.0)], color="crimson", ls=":", lw=1.2)
    ax.set_xlabel("负相体积分数 q")
    ax.set_ylabel("渗流概率")
    ax.set_title(f"(a) 渗流阈值 q_c(ξ=3) = {qc[(64, 3.0)]:.3f}")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for key, c, label in (((64, 3.0), "tab:blue", "ξ = 3"), ((64, 6.0), "tab:green", "ξ = 6")):
        ax.plot(qs, runs[key][1], "o-", color=c, label=label)
    ax.axvline(qc[(64, 3.0)], color="crimson", ls=":", lw=1.2)
    ax.set_xlabel("负相体积分数 q")
    ax.set_ylabel(r"壁面密度 $\alpha = (A/V)\,\xi$")
    ax.set_title("(b) 壁面密度随偏置下降")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[2]
    lams = np.logspace(-24, 12, 601)
    fs = np.logspace(-6, 19, 1201)
    LAM, F = np.meshgrid(lams, fs, indexing="ij")
    w = 1.0 / (F * np.sqrt(2.0 * LAM))
    sigma = (4.0 / 3.0) * np.sqrt(2.0 * LAM) * F ** 3
    thin = w < XI_C / 3.0
    allowed = sigma < s_today
    img = np.zeros_like(LAM)
    img[thin] = 1
    img[allowed] = 2
    img[thin & allowed] = 3
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#440154", "#3b528b", "#21918c", "#fde725"])
    mesh = ax.pcolormesh(lams, fs, img.T, shading="auto", cmap=cmap, vmin=-0.5, vmax=3.5)
    cb = fig.colorbar(mesh, ax=ax, ticks=[0, 1, 2, 3])
    cb.ax.set_yticklabels(["皆不满足", "仅薄壁", "仅界内", "两者皆满足"], fontsize=8)
    ax.plot([1.0], [T_C], "r*", ms=13, label="自然赋值")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"四次项系数 $\lambda_\theta$")
    ax.set_ylabel("相位刚度 f / GeV")
    ax.set_title("(c) 薄壁条件与宇宙学界的交集")
    ax.legend(fontsize=9, loc="lower left")

    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "图-第1001号-畴壁稀有性.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[图] 已保存 {out}")


def main():
    print("=" * 78)
    print("第 1001 号：畴壁稀有性的宇宙学定量（P1-28）")
    print("=" * 78)

    ok1, _ = crit_w1()
    ok2, qc, qs, runs = crit_w2()
    ok3 = crit_w3(qs, runs, qc)
    ok4, sig, sigma_nat, s_today = crit_w4()
    ok5, val, ratio = crit_w5()
    ok6, win = crit_w6(s_today)
    ok7, ctrl = crit_w7(qc, sig, sigma_nat, s_today)
    alpha_qc = np.interp(qc[(64, 3.0)], qs, runs[(64, 3.0)][1])
    ok8, rob = crit_w8(alpha_qc, sigma_nat)

    delta_c = 1.0 - 2.0 * qc[(64, 3.0)]
    rho_rad = np.pi ** 2 * G_STAR * T_C ** 4 / 30.0
    omega0 = alpha_qc * sigma_nat / XI_C / rho_rad
    print("-" * 78)
    print(f"δ_c（ξ=3 档）= 1 - 2 q_c = {delta_c:.4f}")
    print(f"可行分支：δ > δ_c，即负相体积分数 q < {qc[(64, 3.0)]:.4f}")
    print(f"渗流分支的势垒窗口：f < {win['f_max']:.3e} GeV 且 λ_θ > {win['lam_min']:.3e}")
    print(f"自然赋值在形成时刻的壁能占比 Ω_w(t_c) = {omega0:.4f}，"
          f"瞬态主导时刻 {1.0 / omega0:.1f} t_c，标度区主导 {rob['t_scaling_s']:.2e} s")
    print("-" * 78)
    flags = [ok1, ok2, ok3, ok4, ok5, ok6, ok7, ok8]
    print(f"判据合计 {sum(flags)}/8：" + " ".join(
        f"W{i+1}={'PASS' if f else 'FAIL'}" for i, f in enumerate(flags)))

    plot(qs, runs, qc, s_today)


if __name__ == "__main__":
    main()
