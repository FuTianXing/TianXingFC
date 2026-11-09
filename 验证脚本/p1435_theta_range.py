# -*- coding: utf-8 -*-
"""
p1435_theta_offpoint.py
第 1435 号判据：phi0 != pi 工作点的包络射程 -- 一阶链式近似的两端退化
W1 二阶导闭式：数值差分对解析式，theta''(pi)=0
W2 一阶偏差按 sigma^2 标度，系数由 theta'' 与 theta''' 定
W3 射程上界按 |theta'/theta''| 标度（中间工作点），pi 档无上界
W4 精确 theta 分布救回包络（phi0 != pi 的一般化，独立样本）
W5 phi0=0 极点退化：theta'=0，一阶给零抖动，真实抖动按 sigma^2 起

模型：沿用第 1387 号散射矩阵层（全局噪声 S=n^2）
      theta(phi) = arccos(sqrt(1-P) cos(phi/2))
      一阶链式 sigma_theta = sigma * |theta'(phi0)|
      精确分布用 Gauss-Hermite 求积（无抽样噪声）
前置 W0：无噪声 |b_n|^2 与 P sin^2(n theta)/sin^2 theta 一致（五档 phi0）
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = {}


def absmax(a):
    return float(np.max(np.abs(np.asarray(a, dtype=float))))


def rec(key, **kw):
    RES[key] = kw
    print("[" + key + "] " + " ".join(
        "%s=%s" % (k, ("%.6e" % v) if isinstance(v, float) else v)
        for k, v in kw.items()))


def theta_of(phi, P):
    x = np.sqrt(1.0 - P) * np.cos(0.5 * np.asarray(phi, dtype=float))
    return np.arccos(np.clip(x, -1.0, 1.0))


def theta_p(phi, P):
    r = np.sqrt(1.0 - P)
    return r * np.sin(0.5 * phi) / (2.0 * np.sin(theta_of(phi, P)))


def theta_pp(phi, P):
    r = np.sqrt(1.0 - P)
    th = theta_of(phi, P)
    st = np.sin(th)
    ct = np.cos(th)
    return (r * np.cos(0.5 * phi) / (4.0 * st)
            - r * r * np.sin(0.5 * phi) ** 2 * ct / (4.0 * st ** 3))


# ---------------------------------------------------------------- 求积工具
GH_X, GH_W = np.polynomial.hermite.hermgauss(60)


def quad_theta(phi0, sigma, P):
    """E[f(theta)] 用 Gauss-Hermite 求积，权重归一。无抽样噪声。"""
    z = np.sqrt(2.0) * sigma * GH_X
    th = theta_of(phi0 + z, P)
    w = GH_W / np.sqrt(np.pi)
    return th, w


def var_theta(phi0, sigma, P):
    th, w = quad_theta(phi0, sigma, P)
    m1 = float(np.sum(w * th))
    m2 = float(np.sum(w * th ** 2))
    return m2 - m1 * m1


def env_quad(phi0, sigma, P, nn):
    """|<cos(2 n theta)>| 的求积读数（相对 theta0 的相位）。"""
    th, w = quad_theta(phi0, sigma, P)
    th0 = float(theta_of(phi0, P))
    ph = 2.0 * (th - th0)
    return np.array([abs(np.sum(w * np.exp(1j * n * ph))) for n in nn])


# ---------------------------------------------------------------- 散射矩阵
def step(P, phi):
    s = np.sqrt(P)
    r = np.sqrt(1.0 - P)
    cross = np.array([[r, s], [-s, r]], dtype=complex)
    free = np.array([[1.0, 0.0], [0.0, np.exp(1j * phi)]], dtype=complex)
    return free @ cross


def prob_after(P, phi, n):
    U = np.linalg.matrix_power(step(P, phi), n)
    return float(abs(U[1, 0]) ** 2)


def rabi(P, phi, n):
    th = theta_of(phi, P)
    sth2 = 1.0 - (1.0 - P) * np.cos(0.5 * phi) ** 2
    return P * np.sin(n * th) ** 2 / sth2


def prob_batch(P, phis, n):
    """批量 n 步转移概率，独立于 theta 分布公式的实现路径。"""
    phis = np.asarray(phis, dtype=float)
    M = phis.size
    s = np.sqrt(P)
    r = np.sqrt(1.0 - P)
    cross = np.array([[r, s], [-s, r]], dtype=complex)
    free = np.zeros((M, 2, 2), dtype=complex)
    free[:, 0, 0] = 1.0
    free[:, 1, 1] = np.exp(1j * phis)
    Marr = np.einsum('mij,jk->mik', free, cross)
    U = np.zeros((M, 2, 2), dtype=complex)
    U[:, 0, 0] = 1.0
    U[:, 1, 1] = 1.0
    for _ in range(n):
        U = np.einsum('mij,mjk->mik', Marr, U)
    return np.abs(U[:, 1, 0]) ** 2


# ---------------------------------------------------------------- W0 前置
def w0(phis=(0.0, np.pi / 6, np.pi / 3, np.pi / 2, 2 * np.pi / 3, np.pi),
       P=0.25, nmax=12):
    """前置断言用绝对差：部分档位的闭式取值恰为零（如 phi=0 的 n=6），
    相对误差会被 1e-31 的分母放大成假警报。"""
    worst = 0.0
    for phi in phis:
        for n in range(1, nmax + 1):
            num = prob_after(P, phi, n)
            an = rabi(P, phi, n)
            worst = max(worst, abs(num - an))
    print("[W0] phi0 五档无噪声 |b_n|^2 对 Rabi 闭式 max_abs=%.3e" % worst)
    assert worst < 1e-12, "W0 前置失败：theta 定义与散射矩阵不一致"
    return worst


# ---------------------------------------------------------------- W1
def w1(Ps=(0.16, 0.25, 0.49),
       phis=(0.0, np.pi / 6, np.pi / 3, np.pi / 2, 2 * np.pi / 3, np.pi)):
    h = 1e-4
    worst = 0.0
    rows = []
    for P in Ps:
        for phi in phis:
            num = (theta_of(phi + h, P) - 2.0 * theta_of(phi, P) +
                   theta_of(phi - h, P)) / h ** 2
            an = float(theta_pp(phi, P))
            d = abs(num - an) / max(abs(an), 1.0)
            worst = max(worst, d)
            rows.append(dict(P=P, phi=phi, num=float(num), an=an, rel=float(d)))
    zero_at_pi = max(abs(float(theta_pp(np.pi, P))) for P in Ps)
    rec("W1", max_rel=worst, theta_pp_at_pi=zero_at_pi, n_cases=len(rows),
        note="theta'' 数值差分对解析闭式；pi 处为零（拐点）")
    return dict(rows=rows, worst=worst, zero_at_pi=zero_at_pi)


# ---------------------------------------------------------------- W2
def w2(P=0.25, phis=(np.pi / 6, np.pi / 3, np.pi / 2, 2 * np.pi / 3),
       sigmas=(0.02, 0.04, 0.06, 0.08)):
    """一阶方差 (theta' sigma)^2 的偏差：Var - 1st = (theta''^2+theta'theta''')/2 * sigma^4 + O(sigma^6)。
    读数 R = (Var - (theta' sigma)^2) / (sigma^4) 应对上 C = (theta''^2+theta'theta''')/2。
    标度指数由 R 在 sigma 窗口的对数斜率给（应 0，即四阶项系数稳定）。"""
    h = 1e-3
    rows = []
    for phi0 in phis:
        tp = float(theta_p(phi0, P))
        tpp = float(theta_pp(phi0, P))
        tppp = (theta_of(phi0 + 2 * h, P) - 2 * theta_of(phi0 + h, P) +
                2 * theta_of(phi0 - h, P) - theta_of(phi0 - 2 * h, P)) / (2 * h ** 3)
        C_an = 0.5 * tpp ** 2 + tp * float(tppp)
        Rs = []
        for sg in sigmas:
            v = var_theta(phi0, sg, P)
            Rs.append((v - (tp * sg) ** 2) / sg ** 4)
        Rs = np.array(Rs)
        slope = float(np.polyfit(np.log(sigmas), np.log(np.abs(Rs)), 1)[0])
        c_num = float(np.mean(Rs))
        rows.append(dict(phi0=float(phi0), tp=tp, tpp=tpp, tppp=float(tppp),
                         C_an=float(C_an), C_num=c_num,
                         rel=abs(c_num - C_an) / max(abs(C_an), 1e-30),
                         scale_slope=slope))
        print("W2 phi0=%.3f theta'=%.4f theta''=%.4f C_an=%.4e C_num=%.4e "
              "rel=%.2e slope=%.3f" % (phi0, tp, tpp, C_an, c_num,
                                       rows[-1]["rel"], slope))
    worst = max(r["rel"] for r in rows)
    slope_dev = max(abs(r["scale_slope"]) for r in rows)
    rec("W2", max_rel=worst, max_scale_slope_dev=slope_dev,
        rows=[(round(r["phi0"], 3), round(r["C_an"], 5)) for r in rows],
        note="偏差 = C sigma^4，C 含 theta''^2 与 theta' theta''' 两项")
    return dict(rows=rows, worst=worst, slope_dev=slope_dev)


# ---------------------------------------------------------------- W3
def w3(P=0.25, phis=(0.0, np.pi / 6, np.pi / 3, np.pi / 2, 2 * np.pi / 3,
                           np.pi), nn=np.arange(1, 13), tol=1e-2):
    """射程上界：精确包络对一阶预言偏差达 tol 的 sigma。
    sigma_crit 随非线性强度 |theta'/theta''| 单调收缩；pi 档 theta''=0 无上界；
    phi0=0 档 theta'=0（一阶抖动为零），是另一端的退化，射程最小。"""
    rows = []
    for phi0 in phis:
        tp = abs(float(theta_p(phi0, P)))
        tpp = abs(float(theta_pp(phi0, P)))
        lo, hi = 1e-4, 1.2
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            env = env_quad(phi0, mid, P, nn)
            env1 = np.exp(-2.0 * nn ** 2 * (mid * tp) ** 2)
            dev = absmax(env - env1) / max(absmax(env), 1e-30)
            if dev < tol:
                lo = mid
            else:
                hi = mid
        rows.append(dict(phi0=float(phi0), tp=tp, tpp=tpp,
                         ratio=(tp / tpp) if tpp > 1e-12 else float('inf'),
                         sigma_crit=0.5 * (lo + hi)))
        print("W3 phi0=%.3f theta'=%.4f theta''=%.4f ratio=%.3f sigma_crit=%.4f"
              % (phi0, tp, tpp, rows[-1]["ratio"], rows[-1]["sigma_crit"]))
    mid_rows = [r for r in rows if 0.0 < r["ratio"] < np.inf]
    ratios = np.array([r["sigma_crit"] for r in mid_rows])
    scales = np.array([r["ratio"] for r in mid_rows])
    order = np.argsort(scales)
    corr = float(np.corrcoef(np.log(scales), np.log(ratios))[0, 1])
    monotone = bool(np.all(np.diff(ratios[order]) > 0))
    # 同量级检验：sigma_crit * |theta''/theta'| 应落在窄带内（不主张严格比例：
    # 四阶系数 C = theta''^2/2 + theta' theta''' 中 theta' theta''' 与
    # theta''^2/2 同量级甚至更大，故 |theta'/theta''| 只是量级标度）
    band = ratios / scales
    band_lo, band_hi = float(np.min(band)), float(np.max(band))
    pi_row = [r for r in rows if not np.isfinite(r["ratio"])][0]
    low_row = [r for r in rows if r["ratio"] == 0.0][0]
    ratio_end = low_row["sigma_crit"]
    rec("W3", sigma_crit=[(round(r["phi0"], 3), round(r["sigma_crit"], 4))
                          for r in rows],
        monotone=monotone, loglog_corr=corr,
        band=[round(band_lo, 4), round(band_hi, 4)],
        low_tier=float(low_row["sigma_crit"]),
        pi_over_low=float(pi_row["sigma_crit"] / ratio_end),
        pi_tier=float(pi_row["sigma_crit"]),
        note="phi0=0 一阶抖动恒零（定性失效），1%% 阈值 %.3f；pi 最高（无上界）" %
             low_row["sigma_crit"])
    return dict(rows=rows, monotone=monotone, corr=corr,
                band=(band_lo, band_hi), low_tier=float(low_row["sigma_crit"]),
                pi_over_low=float(pi_row["sigma_crit"] / ratio_end),
                pi_tier=float(pi_row["sigma_crit"]))


# ---------------------------------------------------------------- W4
def w4(P=0.25, phis=(0.3, np.pi / 3, np.pi / 2, 2.5, np.pi),
       sigmas=(0.1, 0.2, 0.3), nmax=10, M=20000, seed=17):
    """精确 theta 分布救回包络：散射矩阵独立样本 vs 求积分布 vs 一阶。"""
    rows = []
    for phi0 in phis:
        th0 = float(theta_of(phi0, P))
        sth2 = 1.0 - (1.0 - P) * np.cos(0.5 * phi0) ** 2
        tp = abs(float(theta_p(phi0, P)))
        for sg in sigmas:
            rng = np.random.default_rng(seed + int(phi0 * 100) + int(sg * 100))
            phis_s = phi0 + rng.normal(0.0, sg, M)
            nn = np.arange(1, nmax + 1)
            pn = np.array([np.mean(prob_batch(P, phis_s, int(n))) for n in nn])
            # 求积路径：<|b_n|^2> = <P/(2 sin^2 theta) [1 - cos(2 n theta)]>
            th_q, w_q = quad_theta(phi0, sg, P)
            sth_q = np.sin(th_q) ** 2
            pn_q = np.array([float(np.sum(w_q * P / (2.0 * sth_q) *
                                         (1.0 - np.cos(2.0 * n * th_q))))
                             for n in nn])
            # 一阶预言：包络按 exp(-2 n^2 sigma_theta^2) 压制，theta0 固定
            pn_1 = P / (2.0 * sth2) * (1.0 - np.cos(2.0 * nn * th0) *
                                      np.exp(-2.0 * nn ** 2 * (sg * tp) ** 2))
            dev_q = absmax(pn - pn_q) / max(absmax(pn), 1e-30)
            dev_1 = absmax(pn - pn_1) / max(absmax(pn), 1e-30)
            rows.append(dict(phi0=float(phi0), sigma=float(sg),
                             dev_quad=float(dev_q), dev_1st=float(dev_1)))
            print("W4 phi0=%.3f sigma=%.2f dev_quad=%.3e dev_1st=%.3e"
                  % (phi0, sg, dev_q, dev_1))
    worst_q = max(r["dev_quad"] for r in rows)
    # 最大非线性档：phi0=0.3、sigma=0.3 的一阶偏差应显著
    hard = max(r["dev_1st"] for r in rows)
    rec("W4", max_dev_quad=worst_q, max_dev_1st=hard, n_cases=len(rows),
        note="求积分布对独立样本散射矩阵；一阶在大 |theta''/theta'| 档偏离")
    return dict(rows=rows, worst_q=worst_q, hard=hard)


# ---------------------------------------------------------------- W5
def w5(P=0.25, phi0=0.0, sigmas=(0.02, 0.04, 0.06, 0.08)):
    """极点退化：theta'(0)=0，一阶给零抖动；真实方差 = (1/2) theta''^2 sigma^4。"""
    tp = float(theta_p(phi0, P))
    tpp = float(theta_pp(phi0, P))
    Q_an = 0.5 * tpp ** 2
    rows = []
    for sg in sigmas:
        v = var_theta(phi0, sg, P)
        rows.append(dict(sigma=float(sg), var=float(v), Q=float(v / sg ** 4),
                         sigma_th_1st=float(abs(tp) * sg)))
    Qs = np.array([r["Q"] for r in rows])
    spread = float((np.max(Qs) - np.min(Qs)) / np.mean(Qs))
    rec("W5", theta_p_at_0=tp, Q_an=Q_an, Q_num=float(np.mean(Qs)),
        Q_spread=spread, sigma_th_1st=rows[0]["sigma_th_1st"],
        note="phi0=0 处一阶抖动为零，真实方差按 sigma^4；任何 sigma 一阶都读错")
    return dict(rows=rows, Q_an=Q_an, Q_num=float(np.mean(Qs)),
                spread=spread, tp=tp)


# ---------------------------------------------------------------- 图
def figures(d1, d3, d4):
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.6))
    P = 0.25
    ph = np.linspace(0.0, np.pi, 400)
    a = ax[0]
    a.plot(ph, theta_p(ph, P), "-", lw=1.3, label=r"$\theta'(\varphi)$")
    a.plot(ph, theta_pp(ph, P), "-", lw=1.3, label=r"$\theta''(\varphi)$")
    a.axhline(0.0, color="k", lw=0.6)
    a.axvline(np.pi, color="0.6", ls="--", lw=0.8)
    a.set_xlabel(r"$\varphi_0$")
    a.set_title("W1 derivatives at $P=0.25$")
    a.legend(fontsize=8)

    a = ax[1]
    nn = np.array([r["phi0"] for r in d4["rows"]])
    for phi0 in sorted(set(nn)):
        rr = [r for r in d4["rows"] if r["phi0"] == phi0 and r["sigma"] == 0.2]
        if not rr:
            continue
        r = rr[0]
        env1 = np.exp(-2.0 * np.arange(1, 11) ** 2 *
                      (0.2 * abs(float(theta_p(phi0, P)))) ** 2)
        a.semilogy(np.arange(1, 11), env1, "-", lw=1.0,
                   label=r"1st $\varphi_0=%.2f$" % phi0)
    a.set_xlabel("n")
    a.set_ylabel("envelope (1st order)")
    a.set_title(r"W4 one-scheme spread at $\sigma=0.2$")
    a.legend(fontsize=6)

    a = ax[2]
    mid = [r for r in d3["rows"] if 0.0 < r["ratio"] < np.inf]
    xs = [r["ratio"] for r in mid]
    ys = [r["sigma_crit"] for r in mid]
    a.loglog(xs, ys, "bo", ms=7, label="numerical")
    if len(xs) >= 2:
        c = ys[0] / xs[0]
        a.loglog(sorted(xs), [c * v for v in sorted(xs)], "r--", lw=1.1,
                 label=r"$\propto|\theta'/\theta''|$")
    a.set_xlabel(r"$|\theta'/\theta''|$")
    a.set_ylabel(r"$\sigma_{\rm crit}$ (1% tolerance)")
    a.set_title("W3 reach scaling")
    a.legend(fontsize=8)

    fig.tight_layout()
    os.makedirs("images", exist_ok=True)
    fig.savefig("images/p1435_theta_range.png", dpi=150)
    plt.close(fig)


def main():
    print("=" * 60)
    w0()
    d1 = w1()
    d2 = w2()
    d3 = w3()
    d4 = w4()
    d5 = w5()
    figures(d1, d3, d4)

    ok = {}
    ok["W1"] = (d1["worst"] < 1e-6) and (d1["zero_at_pi"] < 1e-12)
    ok["W2"] = (d2["worst"] < 0.15) and (d2["slope_dev"] < 0.15)
    ok["W3"] = d3["monotone"] and (d3["corr"] > 0.95) and \
        (0.02 < d3["band"][0]) and (d3["band"][1] < 0.35) and \
        (d3["low_tier"] < 0.16) and (d3["pi_over_low"] > 3.0)
    ok["W4"] = (d4["worst_q"] < 3e-2) and (d4["hard"] > 5e-2)
    ok["W5"] = (abs(d5["Q_num"] - d5["Q_an"]) / d5["Q_an"] < 0.10) and \
        (d5["spread"] < 0.10) and (d5["tp"] < 1e-12)

    print("-" * 60)
    n_ok = 0
    for k in ["W1", "W2", "W3", "W4", "W5"]:
        print("%s: %s" % (k, "PASS" if ok[k] else "FAIL"))
        n_ok += int(ok[k])
    print("TOTAL %d/5" % n_ok)

    RES["summary"] = {"pass": ok, "count": "%d/5" % n_ok}
    os.makedirs("_tools", exist_ok=True)
    with open("_tools/_p1435_results.json", "w", encoding="utf-8") as f:
        json.dump(RES, f, ensure_ascii=False, indent=1, default=str)
    print("saved _tools/_p1435_results.json")


if __name__ == "__main__":
    main()
