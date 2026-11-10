# -*- coding: utf-8 -*-
"""第 1535 号判据脚本：2+1 维紧致 U(1) 的禁闭（Wilson 环面积律）。

C1-C5 判 sigma>0、指数抑制、单调性、面积律优于周长律、冷启动 W->1。
运行：python 验证脚本/p1535_u1_confinement.py
"""
import os
import sys
import numpy as np

L = 8
D = 3
BETAS = (1.0, 1.5, 2.0)
EPS = 0.8
THERM = 500
MEAS = 200
EVERY = 10
RS = (1, 2, 3)
FAIL = []


def report(tag, detail, ok):
    print("[%s] %-3s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def build_plaqs():
    out = {}
    for idx in np.ndindex((L,) * D):
        for mu in range(D):
            lst = []
            for nu in range(D):
                if nu == mu:
                    continue
                a, b = (mu, nu) if mu < nu else (nu, mu)
                if a == mu:
                    lst.append((idx, a, b, 1.0))
                    j = list(idx)
                    j[b] = (j[b] - 1) % L
                    lst.append((tuple(j), a, b, -1.0))
                else:
                    lst.append((idx, a, b, -1.0))
                    j = list(idx)
                    j[a] = (j[a] - 1) % L
                    lst.append((tuple(j), a, b, 1.0))
            out[(idx, mu)] = lst
    return out


PLAQS = build_plaqs()


def fangle(theta, start, a, b):
    i = start
    ia = list(i)
    ia[a] = (ia[a] + 1) % L
    ib = list(i)
    ib[b] = (ib[b] + 1) % L
    return (theta[i + (a,)] + theta[tuple(ia) + (b,)]
            - theta[tuple(ib) + (a,)] - theta[i + (b,)])


def sweep(theta, beta, rng):
    for idx in np.ndindex((L,) * D):
        for mu in range(D):
            key = idx + (mu,)
            du = rng.uniform(-EPS, EPS)
            dS = 0.0
            for (st, a, b, sgn) in PLAQS[(idx, mu)]:
                f0 = fangle(theta, st, a, b)
                dS += beta * ((1.0 - np.cos(f0 + sgn * du)) - (1.0 - np.cos(f0)))
            if dS <= 0.0 or rng.random() < np.exp(-dS):
                theta[key] += du


def wilson(theta, R):
    vals = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        for idx in np.ndindex((L,) * D):
            i = list(idx)
            s = 0.0
            for _ in range(R):
                s += theta[tuple(i) + (a,)]
                i[a] = (i[a] + 1) % L
            for _ in range(R):
                s += theta[tuple(i) + (b,)]
                i[b] = (i[b] + 1) % L
            for _ in range(R):
                i[a] = (i[a] - 1) % L
                s -= theta[tuple(i) + (a,)]
            for _ in range(R):
                i[b] = (i[b] - 1) % L
                s -= theta[tuple(i) + (b,)]
            vals.append(np.cos(s))
    return float(np.mean(vals))


def run(beta, rng):
    theta = rng.uniform(-np.pi, np.pi, (L, L, L, D))
    for _ in range(THERM):
        sweep(theta, beta, rng)
    W = {R: [] for R in RS}
    for m in range(MEAS):
        for _ in range(EVERY):
            sweep(theta, beta, rng)
        for R in RS:
            W[R].append(wilson(theta, R))
    return {R: float(np.mean(W[R])) for R in RS}


def fit_sigma(W):
    x2 = np.array([float(R * R) for R in RS])
    x1 = np.array([float(R) for R in RS])
    y = np.log([W[R] for R in RS])
    s2 = np.polyfit(x2, y, 1)
    s1 = np.polyfit(x1, y, 1)
    r2 = float(np.sum((y - np.polyval(s2, x2)) ** 2))
    r1 = float(np.sum((y - np.polyval(s1, x1)) ** 2))
    return -float(s2[0]), -float(s1[0]), r2, r1


def main():
    rng = np.random.default_rng(1535)
    print("[cfg] L=%d D=%d betas=%s therm=%d meas=%d" % (L, D, BETAS, THERM, MEAS))
    sig = {}
    fit = {}
    for b in BETAS:
        W = run(b, rng)
        s, s1, r2, r1 = fit_sigma(W)
        sig[b] = s
        fit[b] = (r2, r1)
        print("[read] beta=%.1f  W=%s  sigma_area=%.4f  sigma_perim=%.4f  resA/resP=%.3f"
              % (b, " ".join("%.4f" % W[R] for R in RS), s, s1, (r2 / r1 if r1 > 0 else 9.9)))

    report("C1", "beta=1.0 的 sigma=%.4f" % sig[1.0], sig[1.0] > 0.0)

    ratio = sig[2.0] / sig[1.0]
    report("C2", "sigma(2.0)/sigma(1.0)=%.3f（期望 <0.3）" % ratio, ratio < 0.3)

    mono = sig[1.0] > sig[1.5] > sig[2.0]
    report("C3", "单调性 %.4f > %.4f > %.4f" % (sig[1.0], sig[1.5], sig[2.0]), mono)

    ok4 = all(fit[b][0] < fit[b][1] for b in BETAS)
    report("C4", "面积律残差 %s 均小于周长律 %s"
           % (["%.2e" % fit[b][0] for b in BETAS], ["%.2e" % fit[b][1] for b in BETAS]), ok4)

    w11 = wilson(np.zeros((L, L, L, D)), 1)
    report("C5", "冷启动 W(1,1)=%.6f" % w11, w11 > 0.95)

    print("[verdict] %s" % ("ALL PASS" if not FAIL else "FAIL: " + ",".join(FAIL)))


if __name__ == "__main__":
    main()
