"""第 2055 号：浴的识别——FK 自身谱隙与元相子晶格声学支无隙谱的判据轮。

背景：第 2051 号判 kink 应变 × 三维声学支为位移型、给欧姆浴，边界条件写的是
「若浴实为 FK 场自身带 PN 隙的模式，则低频谱有隙、无欧姆段，本轮结论不适用」。
本轮判该条件：FK 链小振动谱有隙（ω0=2π√K），元相子晶格声学支无隙（ω→0 当 k→0）。

判据：
J1 均匀链谱隙：数值最低模对解析 2π√K（多档 K，周期边界）；
J2 谱隙与第 2051 号拟合窗的相对位置（主档 K=0.02）；
J3 临界弹性常数 Kc：窗上沿恰等于谱隙时的 K，主档远大于它；
J4 kink 背景窗内连续态计数（多档 K，含 Kc 两侧，扫出转折）；
J5 元相子晶格声子色散的低能无隙性（独立于本轮，体系色散数值验证）；
J6 多档扫描：窗内浴谱 J 的积分随 K 的转折，K<Kc 才有非零段（有区分力）。
"""
import os
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

W_LO, W_HI = 0.04, 0.12  # 第 2051 号拟合窗


def solve_kink(N=400, K=0.02, k=1.0, dt=0.001, iters=200000):
    """FK 链静态 kink：E=sum 0.5k(du-1)^2 + K(1-cos2piu)，固定端点保绕数。"""
    n = np.arange(N, dtype=float)
    u = n + 1.0 / (1.0 + np.exp(-(n - N / 2.0) / 6.0))
    u[0] = 0.0
    u[-1] = float(N)
    for _ in range(iters):
        du = np.diff(u) - 1.0
        g = np.zeros(N)
        g[:-1] -= k * du
        g[1:] += k * du
        g += 2.0 * np.pi * K * np.sin(2.0 * np.pi * u)
        g[0] = 0.0
        g[-1] = 0.0
        u -= dt * g
    return u


def hessian_eigs(u, K=0.02, k=1.0, periodic=False):
    """E 的二阶导矩阵的本征频率（质量取 1）。"""
    N = len(u)
    d = 2.0 * k + (2.0 * np.pi) ** 2 * K * np.cos(2.0 * np.pi * u)
    H = np.diag(d)
    off = -k * np.ones(N - 1)
    H += np.diag(off, 1) + np.diag(off, -1)
    if periodic:
        H[0, -1] = -k
        H[-1, 0] = -k
    lam = np.linalg.eigvalsh(H)
    return np.sqrt(np.clip(lam, 0.0, None))


def count_window(om, lo=W_LO, hi=W_HI, floor=1e-6):
    """拟合窗内（排除数值零模）的模态计数。"""
    return int(np.sum((om > max(lo, floor)) & (om < hi)))


def main():
    N = 400
    K_main = 0.02
    K_crit = (W_HI / (2.0 * np.pi)) ** 2  # 窗上沿恰在谱隙处的 K

    # J1：均匀链谱隙（周期边界，q=0 模精确给 2π√K）
    uni = []
    for K in [0.02, 0.005, 0.00125]:
        u = np.arange(N, dtype=float)
        om = hessian_eigs(u, K=K, periodic=True)
        w0 = 2.0 * np.pi * np.sqrt(K)
        uni.append(
            dict(
                K=K,
                w0_num=float(om[0]),
                w0_analytic=float(w0),
                dev=float(abs(om[0] - w0) / w0),
                ratio_to_window=float(w0 / W_HI),
            )
        )
    j1 = max(x["dev"] for x in uni)
    j2_min_ratio = min(x["ratio_to_window"] for x in uni)

    # J3：临界 K 与主档比值
    j3_ratio = K_main / K_crit

    # J4：kink 背景窗内连续态计数，扫 K 穿 Kc
    kink_rows = []
    for K in [K_main, 0.005, 0.00125, 3.65e-4, 2.0e-4, 1.0e-4]:
        u = solve_kink(N=N, K=K)
        om = hessian_eigs(u, K=K)
        # 离散集体模（平移零模、内部模）之外的最低连续谱缘：第 3 个模态起
        kink_rows.append(
            dict(
                K=K,
                w0_analytic=float(2.0 * np.pi * np.sqrt(K)),
                modes_low=[float(x) for x in om[:4]],
                edge=float(om[2]),
                in_window=count_window(om),
            )
        )
    j4 = all(r["in_window"] == 0 for r in kink_rows if r["K"] > K_crit)

    # J5：元相子晶格声子色散的低能无隙性
    # 色散（第 522/524 号）：ω²=2ωP K0 Σ_a (1-cos k_a lP)，各向同性小 k 极限 ω=c|k|
    lP = 1.0
    c0 = 1.0  # 无量纲化
    kk = np.array([1e-3, 1e-2, 3e-2, 0.1])
    om_ac = 2.0 * c0 * np.abs(np.sin(kk * lP / 2.0)) / lP
    ratios = om_ac / (c0 * kk)  # →1 当 k→0，判无隙：ω(0)=0
    j5 = abs(ratios[-1] - 1.0) < 0.05 and om_ac[0] < 2e-3
    ac_gap = float(om_ac[0])

    # J6：窗内浴谱 J 的积分随 K 扫（J∝ω g(ω)，g 为有隙 DOS，w0=2π√K）
    def gapped_dos(w, w0):
        out = np.zeros_like(w)
        m = w > w0
        out[m] = w[m] / np.sqrt(w[m] ** 2 - w0 ** 2)
        return out

    def j_integral(K):
        w = np.linspace(W_LO, W_HI, 8000)
        return float(np.trapezoid(w * gapped_dos(w, 2.0 * np.pi * np.sqrt(K)), w))

    j_rows = [dict(K=K, J_int=j_integral(K)) for K in [K_main, 0.0005, 3.65e-4, 2.0e-4, 1.0e-4]]
    j_flux_zero_above = all(r["J_int"] == 0.0 for r in j_rows if r["K"] >= 3.65e-4)
    j_flux_nonzero_below = all(r["J_int"] > 0.0 for r in j_rows if r["K"] < 3.65e-4)
    j6 = j_flux_zero_above and j_flux_nonzero_below

    passed = dict(J1=bool(j1 < 1e-3), J2=bool(j2_min_ratio > 1.5), J3=bool(j3_ratio > 10.0),
                  J4=bool(j4), J5=bool(j5), J6=bool(j6))
    n_pass = sum(1 for v in passed.values() if v)

    results = dict(
        window=[W_LO, W_HI],
        J1=dict(rows=uni, max_dev=j1, passed=passed["J1"]),
        J2=dict(min_ratio=j2_min_ratio, passed=passed["J2"]),
        J3=dict(Kc=K_crit, K_main=K_main, ratio=j3_ratio, passed=passed["J3"]),
        J4=dict(rows=kink_rows, passed=passed["J4"]),
        J5=dict(k=[float(x) for x in kk], omega=[float(x) for x in om_ac],
                ratio=[float(x) for x in ratios], ac_gap=ac_gap, passed=passed["J5"]),
        J6=dict(rows=j_rows, passed=passed["J6"]),
        passed=passed, n_pass=n_pass, n_total=len(passed),
    )
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2055_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

    # 图：左 kink 低端谱与窗；中两候选 DOS；右多档 J 积分转折
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    a = ax[0]
    for K, color, lab in [
        (K_main, "#c0392b", f"$K={K_main}$"),
        (1.0e-4, "#8e44ad", "$K=10^{-4}$"),
    ]:
        u = solve_kink(N=N, K=K)
        om = hessian_eigs(u, K=K)
        a.semilogy(np.arange(1, 41), om[:40], "o-", ms=3, color=color, label=lab)
        a.axhline(2.0 * np.pi * np.sqrt(K), color=color, ls=":", lw=1)
    a.axhline(W_HI, color="k", ls="--", lw=1, label="窗上沿 0.12")
    a.axhline(W_LO, color="k", ls="--", lw=1)
    a.set_xlabel("模态序号")
    a.set_ylabel(r"$\omega$")
    a.set_title("(a) kink 低端谱：主档窗内无连续模")
    a.legend(fontsize=8)
    a.set_ylim(1e-6, 3.0)

    b = ax[1]
    w = np.linspace(0.0, 0.6, 1200)
    b.plot(w, gapped_dos(w, 2.0 * np.pi * np.sqrt(K_main)), color="#c0392b", lw=1.5,
           label="FK 有隙 DOS（$K=0.02$）")
    b.plot(w, gapped_dos(w, 2.0 * np.pi * np.sqrt(1.0e-4)), color="#8e44ad", lw=1.2, ls="--",
           label="FK 有隙 DOS（$K=10^{-4}$）")
    b.plot(w, 0.9 * w ** 2, color="#27ae60", lw=1.5, label=r"三维声学支 $\rho\propto\omega^2$")
    b.axvspan(W_LO, W_HI, color="gold", alpha=0.25, label="拟合窗")
    b.set_xlabel(r"$\omega$")
    b.set_ylabel("态密度（任意单位）")
    b.set_title("(b) 两候选在窗内的态密度")
    b.legend(fontsize=8)

    c = ax[2]
    jk = [r["K"] for r in j_rows]
    jv = [r["J_int"] for r in j_rows]
    c.loglog(jk, np.maximum(jv, 1e-12), "o-", color="#2c6ead")
    c.axvline(K_crit, color="#c0392b", ls=":", lw=1.2)
    c.text(K_crit * 1.15, 1e-9, "$K_c$", color="#c0392b", fontsize=10)
    c.set_xlabel("$K$")
    c.set_ylabel("窗内 $\\int J\\,d\\omega$")
    c.set_title("(c) 多档扫描：$K<K_c$ 窗内才有 FK 浴谱")
    c.set_ylim(1e-12, 1e2)

    fig.tight_layout()
    fig.savefig("images/p2055_bath_identification.png", dpi=150)
    print("n_pass", n_pass, "of", len(passed))
    print("J1 max_dev", j1, "J2 min_ratio", j2_min_ratio)
    print("J3 Kc", K_crit, "ratio", j3_ratio)
    print("J4", [(r["K"], r["in_window"], round(r["edge"], 4)) for r in kink_rows])
    print("J5 ratios", ratios, "ac_gap", ac_gap)
    print("J6", [(r["K"], r["J_int"]) for r in j_rows])


if __name__ == "__main__":
    main()
