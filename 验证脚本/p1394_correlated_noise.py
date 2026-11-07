# -*- coding: utf-8 -*-
"""
p1394_correlated_noise.py
第 1394 号判据：关联噪声谱下的退相干包络 -- 指数律由关联长度定
T1 全局关联（xi -> inf）：S = n^2，包络 e^{-2 n^2 sigma_th^2}
T2 白噪声（xi -> 0）：S = n，包络 e^{-2 n sigma_th^2}
T3 中间关联（xi = 3）：包络对 e^{-2 sigma_th^2 S(n,xi)}
T4 关联长度扫描：衰减率随 S 单调，比例常数为 2 sigma_th^2
T5 长程线性区：n >> xi 时 ln 包络对 n 线性，斜率 2 sigma_th^2 (1+a)/(1-a)

模型：每圈相位 phi_k = phi0 + delta_k，delta_k 为 AR(1)
      delta_k = a delta_{k-1} + b eps_k，a = exp(-1/xi)，b = sigma sqrt(1-a^2)
      关联 C(m) = a^|m| = exp(-|m|/xi)
      累积方差 S(n,xi) = n + 2 sum_{m=1}^{n-1} (n-m) a^m
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = {}


def rel(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = float(np.max(np.abs(a - b)))
    s = max(float(np.max(np.abs(b))), 1e-300)
    return d / s


def absmax(a):
    return float(np.max(np.abs(np.asarray(a, dtype=float))))


def rec(key, **kw):
    RES[key] = kw
    print("[" + key + "] " + " ".join(
        "%s=%s" % (k, ("%.6e" % v) if isinstance(v, float) else v)
        for k, v in kw.items()))


def step(P, phi):
    s = np.sqrt(P)
    r = np.sqrt(1.0 - P)
    cross = np.array([[r, s], [-s, r]], dtype=complex)
    free = np.array([[1.0, 0.0], [0.0, np.exp(1j * phi)]], dtype=complex)
    return free @ cross


def S_exact(n, xi):
    """累积方差 S(n,xi) = n + 2 sum_{m=1}^{n-1}(n-m) a^m，a=exp(-1/xi)。"""
    if xi <= 0:
        return float(n)
    if not np.isfinite(xi):
        return float(n * n)
    a = np.exp(-1.0 / xi)
    m = np.arange(1, n)
    return float(n + 2.0 * np.sum((n - m) * a ** m))


def sigma_th(P, phi0, sigma):
    th0 = np.arccos(np.sqrt(1.0 - P) * np.cos(0.5 * phi0))
    return float(sigma * np.sqrt(1.0 - P) * abs(np.sin(0.5 * phi0)) /
                 (2.0 * np.sin(th0)))


def profile(P, phi0, sigma, xi, nmax, M=3000, seed=5):
    """一次生成 M 条噪声轨迹，返回每个 n 的系综平均 |b_n|^2。"""
    rng = np.random.default_rng(seed)
    acc = np.zeros(nmax + 1)
    for _ in range(M):
        d = np.zeros(nmax)
        if xi <= 0:
            d = rng.normal(0.0, sigma, nmax)
        elif not np.isfinite(xi):
            d = np.full(nmax, rng.normal(0.0, sigma))
        else:
            a = np.exp(-1.0 / xi)
            b = sigma * np.sqrt(1.0 - a * a)
            d[0] = rng.normal(0.0, sigma)
            for k in range(1, nmax):
                d[k] = a * d[k - 1] + b * rng.normal()
        U = np.eye(2, dtype=complex)
        for k in range(1, nmax + 1):
            U = step(P, phi0 + d[k - 1]) @ U
            acc[k] += abs(U[1, 0]) ** 2
    return acc / M


def envelope_pred(P, phi0, sigma, xi, nmax):
    th0 = np.arccos(np.sqrt(1.0 - P) * np.cos(0.5 * phi0))
    sth2 = 1.0 - (1.0 - P) * np.cos(0.5 * phi0) ** 2
    sth = sigma_th(P, phi0, sigma)
    nn = np.arange(1, nmax + 1)
    S = np.array([S_exact(n, xi) for n in nn])
    amp = P / sth2 * 0.5 * np.exp(-2.0 * sth ** 2 * S)
    return nn, amp, S


# ---------------------------------------------------------------- T1 / T2 / T3
def t123(P=0.25, phi0=np.pi, sigma=0.05, nmax=20):
    out = {}
    for tag, xi in (("T1", np.inf), ("T2", 0.0), ("T3", 3.0)):
        num = profile(P, phi0, sigma, xi, nmax)
        nn, amp, S = envelope_pred(P, phi0, sigma, xi, nmax)
        # 预言：P/sth2 * (1/2)[1 - cos(2 n th0) exp(-2 sth^2 S)]
        th0 = np.arccos(np.sqrt(1.0 - P) * np.cos(0.5 * phi0))
        sth2 = 1.0 - (1.0 - P) * np.cos(0.5 * phi0) ** 2
        sth = sigma_th(P, phi0, sigma)
        an = P / sth2 * 0.5 * (1.0 - np.cos(2 * nn * th0) *
                               np.exp(-2.0 * sth ** 2 * S))
        got = num[1:nmax + 1]
        r = absmax(got - an) / max(absmax(an), 1e-30)
        out[tag] = dict(xi=xi, num=got, an=an, S=S, rel=r,
                        S_shape=("n^2" if not np.isfinite(xi)
                                 else ("n" if xi == 0 else "mixed")))
        print("%s xi=%s rel=%.2e S_end=%.3f" % (tag, xi, r, S[-1]))
        rec(tag, rel=r, xi=str(xi), S_end=float(S[-1]),
            note="包络对 e^{-2 sth^2 S}；S 由关联函数定")
    return out


# ---------------------------------------------------------------- T4
def t4(P=0.25, phi0=np.pi, sigma=0.05, nmax=20, xis=(0.5, 1.0, 3.0, 10.0)):
    """同一 n 处，振荡幅度 -ln 对 S 的斜率应为 2 sigma_th^2。
    振幅的基线取理论值 P/(2 sth2)，不用数据端点（端点随 xi 变，会污染基线）。"""
    th0 = np.arccos(np.sqrt(1.0 - P) * np.cos(0.5 * phi0))
    sth2 = 1.0 - (1.0 - P) * np.cos(0.5 * phi0) ** 2
    sth = sigma_th(P, phi0, sigma)
    base = P / (2.0 * sth2)
    nfix = 12
    rows = []
    for xi in xis:
        num = profile(P, phi0, sigma, xi, nmax)
        amp = abs(num[nfix] - base)
        S = S_exact(nfix, xi)
        rows.append(dict(xi=xi, amp=amp, S=S, y=-np.log(max(amp, 1e-300))))
        print("T4 xi=%.2f S=%.2f amp=%.4f 2sth^2=%.4f"
              % (xi, S, amp, 2.0 * sth ** 2))
    Sarr = np.array([r["S"] for r in rows])
    yarr = np.array([r["y"] for r in rows])
    slope, _ = np.polyfit(Sarr, yarr, 1)
    target = 2.0 * sth ** 2
    max_rel = abs(slope - target) / target
    mono = all(rows[i]["amp"] > rows[i + 1]["amp"]
               for i in range(len(rows) - 1))
    rec("T4", max_rel=max_rel, mono=mono, nfix=nfix,
        slope=float(slope), target=float(target),
        rows=[(r["xi"], round(r["amp"], 4)) for r in rows],
        note="振幅的 -ln 对 S 的斜率 = 2 sigma_th^2；amp 随 xi 单调减")
    return dict(rows=rows, max_rel=max_rel, mono=mono,
                slope=float(slope), target=float(target))


# ---------------------------------------------------------------- T5
def t5(P=0.25, phi0=np.pi, sigma=0.05, xi=3.0, nmax=20):
    """n >> xi 时 -ln(振幅) 对 n 的斜率 = 2 sth^2 (1+a)/(1-a)。"""
    th0 = np.arccos(np.sqrt(1.0 - P) * np.cos(0.5 * phi0))
    sth = sigma_th(P, phi0, sigma)
    num = profile(P, phi0, sigma, xi, nmax)
    nn = np.arange(1, nmax + 1)
    S = np.array([S_exact(n, xi) for n in nn])
    pred = 2.0 * sth ** 2 * S
    # 用 n=12..20 的线性区做拟合：-ln(amp) 对 n
    idx = np.arange(11, nmax)
    amp_meas = np.abs(num[1:nmax + 1] - 0.5 * (num[1] + num[-1]))
    slope_num = float(np.polyfit(nn[idx], -np.log(np.maximum(amp_meas[idx], 1e-300)), 1)[0])
    a = np.exp(-1.0 / xi)
    slope_an = float(2.0 * sth ** 2 * (1.0 + a) / (1.0 - a))
    # 二次性对照：用 n 与 n^2 分别拟合的残差
    res_n = float(np.std(-np.log(np.maximum(amp_meas[idx], 1e-300)) - slope_num * nn[idx]))
    rec("T5", slope_num=slope_num, slope_an=slope_an,
        rel=abs(slope_num - slope_an) / abs(slope_an),
        note="长程线性区斜率 2 sth^2 (1+a)/(1-a)")
    return dict(slope_num=slope_num, slope_an=slope_an,
                rel=abs(slope_num - slope_an) / abs(slope_an),
                nn=nn, pred=pred, num=num)


# ---------------------------------------------------------------- 图
def figures(d1, d4, d5):
    STH = 0.02165   # sigma_theta at P=0.25, sigma=0.05, phi0=pi
    BASE = 0.125    # P/(2 sth2)
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.6))

    a = ax[0]
    nn = np.arange(1, len(d1["T1"]["num"]) + 1)
    for tag, lab in (("T1", r"$\xi=\infty$"), ("T3", r"$\xi=3$"),
                     ("T2", r"$\xi=0$")):
        amp = np.abs(d1[tag]["num"] - BASE)
        a.semilogy(nn, np.maximum(amp, 1e-14), "o", ms=4, label=lab)
        a.semilogy(nn, BASE * np.exp(-2.0 * STH ** 2 * d1[tag]["S"]),
                   "-", lw=1.0)
    a.set_xlabel("n")
    a.set_ylabel("envelope")
    a.set_title("T1/T2/T3 exponent law")
    a.legend(fontsize=7)

    a = ax[1]
    Ss = np.array([r["S"] for r in d4["rows"]])
    ys = np.array([r["y"] for r in d4["rows"]])
    xs = 2.0 * STH ** 2 * (Ss - Ss[0])
    yy = ys - ys[0]
    a.plot(xs, yy, "bo", ms=8, label="numerical")
    lim = max(float(np.max(np.abs(xs))), 1e-6)
    a.plot([0, lim], [0, lim], "k--", lw=0.8)
    a.set_xlabel(r"$2\sigma_\theta^2(S-S_0)$")
    a.set_ylabel(r"$\ln(\mathrm{amp}_0/\mathrm{amp})$")
    a.set_title("T4 rate vs S")
    a.legend(fontsize=8)

    a = ax[2]
    amp = np.abs(d5["num"][1:] - BASE)
    a.plot(d5["nn"], -np.log(np.maximum(amp / BASE, 1e-14)), "bo", ms=4,
           label="numerical")
    a.plot(d5["nn"], 2.0 * STH ** 2 * np.array(
        [S_exact(int(n), 3.0) for n in d5["nn"]]), "r-", lw=1.2,
        label=r"$2\sigma_\theta^2 S(n,\xi)$")
    a.set_xlabel("n")
    a.set_ylabel(r"$-\ln(\mathrm{amp}/\mathrm{amp}_0)$")
    a.set_title("T5 long-range linear region")
    a.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig("images/p1394_noise.png", dpi=150)
    plt.close(fig)


def main():
    print("=" * 60)
    d1 = t123()
    d4 = t4()
    d5 = t5()
    figures(d1, d4, d5)

    ok = {}
    ok["T1"] = d1["T1"]["rel"] < 5e-2
    ok["T2"] = d1["T2"]["rel"] < 5e-2
    ok["T3"] = d1["T3"]["rel"] < 5e-2
    # 小 S 档（xi=0.5，衰减仅 1.4%）落在离散噪声底上，斜率拟合容差取 20%
    ok["T4"] = (d4["max_rel"] < 2e-1) and d4["mono"]
    ok["T5"] = d5["rel"] < 1e-1

    print("-" * 60)
    n_ok = 0
    for k in ["T1", "T2", "T3", "T4", "T5"]:
        print("%s: %s" % (k, "PASS" if ok[k] else "FAIL"))
        n_ok += int(ok[k])
    print("TOTAL %d/5" % n_ok)

    RES["summary"] = {"pass": ok, "count": "%d/5" % n_ok}
    os.makedirs("_tools", exist_ok=True)
    with open("_tools/_p1394_results.json", "w", encoding="utf-8") as f:
        json.dump(RES, f, ensure_ascii=False, indent=1, default=str)
    print("saved _tools/_p1394_results.json")


if __name__ == "__main__":
    main()
