# -*- coding: utf-8 -*-
"""第 1539 号判据脚本：3+1 维紧致 U(1) 的去禁闭相与 beta_c 定位。

D1-D5 判弱耦合侧的面积律消失（周长律）与强耦合侧的面积律，定位相变。
运行：python 验证脚本/p1539_u1_deconfinement.py
"""
import os
import sys
import numpy as np

L = 6
D = 4
BETAS = (0.9, 1.3, 1.6, 2.0)
EPS = 0.7
THERM = 300
MEAS = 160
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
            du = rng.uniform(-EPS, EPS)
            dS = 0.0
            for (st, a, b, sgn) in PLAQS[(idx, mu)]:
                f0 = fangle(theta, st, a, b)
                dS += beta * ((1.0 - np.cos(f0 + sgn * du)) - (1.0 - np.cos(f0)))
            if dS <= 0.0 or rng.random() < np.exp(-dS):
                theta[idx + (mu,)] += du


def wilson(theta, R):
    vals = []
    for a in range(D):
        for b in range(a + 1, D):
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
    theta = rng.uniform(-np.pi, np.pi, (L,) * D + (D,))
    for _ in range(THERM):
        sweep(theta, beta, rng)
    W = {R: [] for R in RS}
    for _ in range(MEAS):
        for _ in range(EVERY):
            sweep(theta, beta, rng)
        for R in RS:
            W[R].append(wilson(theta, R))
    return {R: float(np.mean(W[R])) for R in RS}


def fits(W):
    y = np.log([W[R] for R in RS])
    x2 = np.array([float(R * R) for R in RS])
    x1 = np.array([float(R) for R in RS])
    s2 = np.polyfit(x2, y, 1)
    s1 = np.polyfit(x1, y, 1)
    r2 = float(np.sum((y - np.polyval(s2, x2)) ** 2))
    r1 = float(np.sum((y - np.polyval(s1, x1)) ** 2))
    return -float(s2[0]), -float(s1[0]), r2, r1


def main():
    rng = np.random.default_rng(1539)
    print("[cfg] L=%d D=%d betas=%s" % (L, D, BETAS))
    sig = {}
    fit = {}
    for b in BETAS:
        W = run(b, rng)
        s, s1, r2, r1 = fits(W)
        sig[b] = s
        fit[b] = (r2, r1)
        print("[read] beta=%.1f W=%s sigma=%.4f mu=%.4f resA=%.2e resP=%.2e"
              % (b, " ".join("%.4f" % W[R] for R in RS), s, s1, r2, r1))

    report("D1", "beta=0.9 的 sigma=%.4f（期望 >0.1）" % sig[0.9], sig[0.9] > 0.1)
    ratio = sig[2.0] / sig[0.9]
    report("D2", "sigma(2.0)/sigma(0.9)=%.3f（期望 <0.1，面积律消失）" % ratio, ratio < 0.1)
    drop = sig[0.9] - sig[2.0]
    report("D3", "sigma 落差 %.4f（期望 >0.2）" % drop, drop > 0.2)
    report("D4", "beta=2.0 的周长律残差 %.2e 小于面积律 %.2e"
           % (fit[2.0][1], fit[2.0][0]), fit[2.0][1] < fit[2.0][0])
    w11 = wilson(np.zeros((L,) * D + (D,)), 1)
    report("D5", "冷启动 W(1,1)=%.6f" % w11, w11 > 0.95)

    print("[verdict] %s" % ("ALL PASS" if not FAIL else "FAIL: " + ",".join(FAIL)))


if __name__ == "__main__":
    main()
