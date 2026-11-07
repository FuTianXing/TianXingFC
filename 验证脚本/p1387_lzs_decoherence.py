# -*- coding: utf-8 -*-
"""
p1387_lzs_decoherence.py
第 1387 号判据：多圈 Landau-Zener-Stückelberg -- 干涉衰减与退相干稳态
S1 单步基线（n=1 给 P）
S2 无退相干的 Rabi 振荡闭式
S3 小退相干的包络按 exp(-2 n^2 sigma_theta^2) 压制
S4 固定相位的长期平均：phi=0 给 1/2、phi=pi/2 给 P/2
S5 相位均匀随机的稳态趋于 sqrt(P)/2（不是 1/2）

模型：每步一次穿越的 2x2 幺正矩阵
      U(phi) = [[sqrt(1-P), sqrt(P) e^{i phi}],
                [-sqrt(P) e^{-i phi}, sqrt(1-P)]]
      本征值 e^{+-i theta}，cos(theta) = sqrt(1-P) cos(phi)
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
    """一步 = 一次穿越 + 一段自由演化（相对相位 phi 挂在自由演化上）。
    只把相位挂进穿越矩阵会让它被吸收进整体相位、不进本征值，那样 phi 完全无效。"""
    s = np.sqrt(P)
    r = np.sqrt(1.0 - P)
    cross = np.array([[r, s], [-s, r]], dtype=complex)
    free = np.array([[1.0, 0.0], [0.0, np.exp(1j * phi)]], dtype=complex)
    return free @ cross


def prob_after(P, phi, n):
    M = step(P, phi)
    U = np.eye(2, dtype=complex)
    for _ in range(n):
        U = M @ U
    return float(abs(U[1, 0]) ** 2)


def theta_of(P, phi):
    return float(np.arccos(np.sqrt(1.0 - P) * np.cos(0.5 * phi)))


def rabi(P, phi, n):
    th = theta_of(P, phi)
    sth2 = 1.0 - (1.0 - P) * np.cos(0.5 * phi) ** 2
    return P * np.sin(n * th) ** 2 / sth2


# ---------------------------------------------------------------- S1 / S2
def s12(P=0.25, phis=(0.0, np.pi / 3, np.pi / 2, 2.0), nmax=12):
    base = []
    for phi in phis:
        base.append((phi, prob_after(P, phi, 1), P))
    base_rel = max(abs(g - P) / P for (_, g, _) in base)
    rows = {}
    worst = 0.0
    for phi in phis:
        num = np.array([prob_after(P, phi, n) for n in range(1, nmax + 1)])
        an = np.array([rabi(P, phi, n) for n in range(1, nmax + 1)])
        rows[phi] = (num, an)
        worst = max(worst, absmax(num - an) / max(absmax(an), 1e-30))
    rec("S1", base_rel=base_rel, P=P, note="n=1 的转移概率等于 P")
    rec("S2", max_rel=worst, P=P,
        nmax=nmax, note="Rabi 闭式 P/(1-r^2cos^2) sin^2(n theta)")
    return dict(rows=rows, base_rel=base_rel, max_rel=worst)


# ---------------------------------------------------------------- S3
def s3(P=0.25, phi0=np.pi, sigmas=(0.02, 0.05), nmax=12, M=4000, seed=11):
    rng = np.random.default_rng(seed)
    rows = []
    for sig in sigmas:
        th0 = theta_of(P, phi0)
        sth = sig * np.sqrt(1.0 - P) * abs(np.sin(0.5 * phi0)) / (2.0 * np.sin(th0))
        num = []
        for n in range(1, nmax + 1):
            phis = rng.normal(phi0, sig, M)
            vals = [prob_after(P, float(ph), n) for ph in phis]
            num.append(float(np.mean(vals)))
        num = np.array(num)
        # 预言：P/sth2 * (1/2)[1 - cos(2 n th0) exp(-2 n^2 sth^2)]
        sth2 = 1.0 - (1.0 - P) * np.cos(0.5 * phi0) ** 2
        nn = np.arange(1, nmax + 1)
        an = P / sth2 * 0.5 * (1.0 - np.cos(2 * nn * th0) *
                               np.exp(-2.0 * nn ** 2 * sth ** 2))
        env = np.exp(-2.0 * nn ** 2 * sth ** 2)
        rows.append(dict(sigma=sig, sigma_th=sth, num=num, an=an, env=env,
                         rel=absmax(num - an) / max(absmax(an), 1e-30)))
        print("S3 sigma=%.3f sigma_th=%.5f rel=%.2e" %
              (sig, sth, rows[-1]["rel"]))
    max_rel = max(r["rel"] for r in rows)
    rec("S3", max_rel=max_rel, sigmas=list(sigmas),
        note="包络按 exp(-2 n^2 sigma_th^2) 压制")
    return dict(rows=rows, max_rel=max_rel)


# ---------------------------------------------------------------- S4
def s4(P=0.25, nlong=4000):
    rows = []
    for phi in (0.0, np.pi):
        vals = [prob_after(P, phi, n) for n in range(1, nlong + 1)]
        avg = float(np.mean(vals))
        den = P / (2.0 * (P + (1.0 - P) * np.sin(0.5 * phi) ** 2))
        rows.append(dict(phi=phi, avg=avg, an=den,
                         rel=abs(avg - den) / max(abs(den), 1e-30)))
        print("S4 phi=%.3f avg=%.5f an=%.5f rel=%.2e" %
              (phi, avg, den, rows[-1]["rel"]))
    max_rel = max(r["rel"] for r in rows)
    rec("S4", max_rel=max_rel, rows=[(r["phi"], round(r["avg"], 4),
                                      round(float(r["an"]), 4)) for r in rows],
        note="固定相位的长期平均：phi=0 给 1/2、phi=pi 给 P/2")
    return dict(rows=rows, max_rel=max_rel)


# ---------------------------------------------------------------- S5
def time_avg(P, phi, n):
    M = step(P, phi)
    U = np.eye(2, dtype=complex)
    s = 0.0
    for _ in range(n):
        U = M @ U
        s += abs(U[1, 0]) ** 2
    return s / n


def s5(Ps=(0.25, 0.49, 0.81), nlong=1200, M=800, seed=7):
    """相位均匀随机的稳态。每个样本取时间平均（而非末值），
    因为 sin^2(k theta) 的遍历平均需要 k 足够多，末值噪声大。"""
    rng = np.random.default_rng(seed)
    rows = []
    for P in Ps:
        phis = rng.uniform(0.0, 2.0 * np.pi, M)
        vals = [time_avg(P, float(ph), nlong) for ph in phis]
        avg = float(np.mean(vals))
        an = float(np.sqrt(P) / 2.0)
        rows.append(dict(P=P, avg=avg, an=an,
                         rel=abs(avg - an) / max(abs(an), 1e-30)))
        print("S5 P=%.3f avg=%.5f sqrt(P)/2=%.5f rel=%.2e" %
              (P, avg, an, rows[-1]["rel"]))
    max_rel = max(r["rel"] for r in rows)
    rec("S5", max_rel=max_rel,
        rows=[(r["P"], round(r["avg"], 4), round(r["an"], 4)) for r in rows],
        note="相位均匀随机的稳态趋于 sqrt(P)/2")
    return dict(rows=rows, max_rel=max_rel)


# ---------------------------------------------------------------- 图
def figures(d2, d3, d5):
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.6))

    a = ax[0]
    nn = np.arange(1, 13)
    for phi, (num, an) in d2["rows"].items():
        a.plot(nn, num, "o", ms=4, label=r"$\varphi=%.2f$" % phi)
        a.plot(nn, an, "-", lw=1.0)
    a.set_xlabel("n (rounds)")
    a.set_ylabel(r"$|b_n|^2$")
    a.set_title("S2 Rabi oscillation")
    a.legend(fontsize=7)

    a = ax[1]
    for r in d3["rows"]:
        nn = np.arange(1, len(r["num"]) + 1)
        a.plot(nn, r["num"], "o", ms=5, label=r"$\sigma=%.2f$" % r["sigma"])
        a.plot(nn, r["an"], "-", lw=1.0)
    a.set_xlabel("n")
    a.set_ylabel(r"$\langle|b_n|^2\rangle$")
    a.set_title("S3 decoherence (points vs lines)")
    a.legend(fontsize=7)

    a = ax[2]
    Ps = [r["P"] for r in d5["rows"]]
    av = [r["avg"] for r in d5["rows"]]
    an = [r["an"] for r in d5["rows"]]
    a.plot(Ps, av, "bo", ms=8, label="numerical")
    a.plot(Ps, an, "r-", lw=1.2, label=r"$\sqrt{P}/2$")
    a.set_xlabel("P")
    a.set_ylabel(r"$\langle|b_\infty|^2\rangle$")
    a.set_title("S5 decoherent steady state")
    a.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig("images/p1387_lzs.png", dpi=150)
    plt.close(fig)


def main():
    print("=" * 60)
    d2 = s12()
    d3 = s3()
    d4 = s4()
    d5 = s5()
    figures(d2, d3, d5)

    ok = {}
    ok["S1"] = RES["S1"]["base_rel"] < 1e-14
    ok["S2"] = RES["S2"]["max_rel"] < 1e-10
    ok["S3"] = RES["S3"]["max_rel"] < 5e-2
    ok["S4"] = RES["S4"]["max_rel"] < 5e-2
    ok["S5"] = RES["S5"]["max_rel"] < 5e-2

    print("-" * 60)
    n_ok = 0
    for k in ["S1", "S2", "S3", "S4", "S5"]:
        print("%s: %s" % (k, "PASS" if ok[k] else "FAIL"))
        n_ok += int(ok[k])
    print("TOTAL %d/5" % n_ok)

    RES["summary"] = {"pass": ok, "count": "%d/5" % n_ok}
    os.makedirs("_tools", exist_ok=True)
    with open("_tools/_p1387_results.json", "w", encoding="utf-8") as f:
        json.dump(RES, f, ensure_ascii=False, indent=1, default=str)
    print("saved _tools/_p1387_results.json")


if __name__ == "__main__":
    main()
