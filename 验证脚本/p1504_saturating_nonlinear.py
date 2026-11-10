# -*- coding: utf-8 -*-
"""第 1504 号判据脚本：饱和型非线性的首阶修正（零维）。

N1-N6 判实测的稳态均值与涨落是否服从自洽闭式
    kappa_e = kappa + 2 beta rho,  V = lam/(kappa_e(2-kappa_e dt)),
    kappa rho + beta rho^2 + beta V = lam.
运行：python 验证脚本/p1504_saturating_nonlinear.py
"""
import os
import sys
import numpy as np

KAP = 1.0
LAM = 100.0
DT = 0.01
T = 20.0
BURN = 500
NC = 200
NR = 200
BETAS = (0.0, 5e-4, 1e-3, 2e-3)
SEED_OFF = int(os.environ.get("SEED_OFF", "0"))


def predict(beta, dt=DT, lam=LAM):
    """自洽解：返回 (rho, V, W, kappa_e, 迭代残差)。"""
    rho = lam / KAP
    for _ in range(500):
        ke = KAP + 2.0 * beta * rho
        V = lam / (ke * (2.0 - ke * dt))
        disc = KAP * KAP - 4.0 * beta * (beta * V - lam)
        if disc <= 0:
            raise ValueError("disc<=0: beta=%g" % beta)
        new = (-KAP + np.sqrt(disc)) / (2.0 * beta) if abs(beta) > 1e-15 else lam / KAP
        if abs(new - rho) < 1e-15:
            rho = new
            break
        rho = new
    ke = KAP + 2.0 * beta * rho
    V = lam / (ke * (2.0 - ke * dt))
    return rho, V, np.sqrt(V) / rho, ke, abs(new - rho)


def simulate(beta, rng, dt=DT, lam=LAM, Ttot=T, C=NC, R=NR, burn=None):
    """返回 (rho_mean, V)。"""
    K = int(round(Ttot / dt))
    if burn is None:
        burn = K // 4
    s1 = 0.0
    s2 = 0.0
    cnt = 0
    for _ in range(R):
        n = np.zeros(C)
        ks = rng.poisson(lam * dt, size=(K, C)).astype(float)
        for i in range(K):
            n = n + dt * (-KAP * n - beta * n * n) + ks[i]
            if i >= burn:
                s1 += float(n.sum())
                s2 += float((n * n).sum())
                cnt += C
    mean = s1 / cnt
    var = s2 / cnt - mean * mean
    return mean, var


def rel(a, b):
    return abs(a - b) / abs(b)


def plot(pred, got, pn, gn):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.7))
    bsp = np.array(BETAS) * 1e3
    xs = np.linspace(-1.0, 2.0, 40)
    pr = [predict(b / 1e3) for b in xs]
    W00 = np.sqrt(LAM / (KAP * (2.0 - KAP * DT))) / (LAM / KAP)

    ax = axes[0]
    ax.plot(xs, [p[0] for p in pr], "k-", lw=1.2, label="self-consistent")
    ax.plot(bsp, [got[b][0] for b in BETAS], "o", ms=5, label="simulation")
    ax.plot([-1.0], [gn[0]], "s", mfc="none", ms=6, label=r"$\beta<0$")
    ax.axhline(LAM / KAP, ls=":", lw=0.8, color="gray")
    ax.set_xlabel(r"$\beta\times10^3$")
    ax.set_ylabel(r"$\bar\rho$")
    ax.set_title("(a) mean")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(xs, [p[1] for p in pr], "k-", lw=1.2)
    ax.plot(bsp, [got[b][1] for b in BETAS], "o", ms=5, label="simulation")
    ax.plot([-1.0], [gn[1]], "s", mfc="none", ms=6, label=r"$\beta<0$")
    ax.plot([-1.0], [pn[1]], "x", ms=6, color="k")
    ax.set_xlabel(r"$\beta\times10^3$")
    ax.set_ylabel(r"$V$")
    ax.set_title("(b) variance")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)

    ax = axes[2]
    ax.plot(xs, [(np.sqrt(p[1]) / p[0] / W00 - 1.0) * 100 for p in pr], "k-", lw=1.2)
    ax.plot(bsp, [(np.sqrt(got[b][1]) / got[b][0] / W00 - 1.0) * 100 for b in BETAS],
            "o", ms=5)
    ax.plot([-1.0], [(np.sqrt(gn[1]) / gn[0] / W00 - 1.0) * 100], "s", mfc="none", ms=6)
    ax.set_xlabel(r"$\beta\times10^3$")
    ax.set_ylabel(r"change of $W$ (\%)")
    ax.set_title("(c) relative fluctuation: nearly blind")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig("images/p1504_saturating_nonlinear.png", dpi=150)
    print("figure saved: images/p1504_saturating_nonlinear.png")


def main():
    rng = np.random.default_rng(1504 + SEED_OFF)
    print("[cfg] kappa=%.1f lam=%.1f dt=%g T=%g C=%d R=%d SEED_OFF=%d"
          % (KAP, LAM, DT, T, NC, NR, SEED_OFF))

    # 预言表
    pred = {}
    for b in BETAS:
        pred[b] = predict(b)
    for b in BETAS:
        r, V, W, ke, res = pred[b]
        print("[pred] beta=%.4g rho=%.4f V=%.3f W=%.6f kappa_e=%.4f res=%.1e"
              % (b, r, V, W, ke, res))

    # 模拟
    got = {}
    for b in BETAS:
        got[b] = simulate(b, rng)
        r, V, W, ke, _ = pred[b]
        print("[sim ] beta=%.4g rho=%.4f(%.2f%%) V=%.3f(%.2f%%) W=%.6f"
              % (b, got[b][0], rel(got[b][0], r) * 100,
                 got[b][1], rel(got[b][1], V) * 100,
                 float(np.sqrt(got[b][1]) / got[b][0])))

    # N1：三档 beta>0 的均值
    n1 = max(rel(got[b][0], pred[b][0]) for b in BETAS if b > 0)
    print("[N1] rho 最大相对偏差 %.3f%%  对 1%%" % (n1 * 100))

    # N2：三档 beta>0 的方差
    n2 = max(rel(got[b][1], pred[b][1]) for b in BETAS if b > 0)
    print("[N2] V 最大相对偏差 %.3f%%  对 3%%" % (n2 * 100))

    # N3：beta=0 对 1499 闭式
    V0 = LAM / (KAP * (2.0 - KAP * DT))
    W0 = np.sqrt(V0) / (LAM / KAP)
    n3 = rel(got[0.0][1], V0)
    print("[N3] beta=0 的 V=%.4f 对 1499 闭式 %.4f（偏 %.3f%%）W=%.6f"
          % (got[0.0][1], V0, n3 * 100, W0))

    # N4：反号档
    bn = -1e-3
    pn = predict(bn)
    gn = simulate(bn, rng)
    n4r = rel(gn[0], pn[0])
    n4v = rel(gn[1], pn[1])
    print("[N4] beta=%.4g rho=%.4f(%.2f%%) V=%.3f(%.2f%%) pred rho=%.4f V=%.3f"
          % (bn, gn[0], n4r * 100, gn[1], n4v * 100, pn[0], pn[1]))

    # N5：dt 对照
    dt2 = DT / 2.0
    g5 = simulate(2e-3, rng, dt=dt2, Ttot=T, burn=int(round(T / dt2)) // 4)
    p5 = predict(2e-3, dt=dt2)
    n5 = rel(g5[1], p5[1])
    print("[N5] dt=%.4g 的 V=%.4f 对自洽 %.4f（偏 %.3f%%）rho=%.4f"
          % (dt2, g5[1], p5[1], n5 * 100, g5[0]))

    # N6：自洽迭代残差
    n6 = max(pred[b][4] for b in BETAS)
    print("[N6] 自洽迭代最大残差 %.2e" % n6)

    print("[verdict] N1 %s  N2 %s  N3 %s  N4 %s  N5 %s  N6 %s"
          % tuple("PASS" if ok else "FAIL" for ok in
                  (n1 < 0.01, n2 < 0.03, n3 < 0.015, n4r < 0.02 and n4v < 0.03,
                   n5 < 0.03, n6 < 1e-12)))

    if "--plot" in sys.argv:
        plot(pred, got, pn, gn)


if __name__ == "__main__":
    main()
