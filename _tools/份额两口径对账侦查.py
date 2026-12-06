"""份额两口径对账侦查：亏空深度 delta=1-|w| 与相干度平方 C=|z|^2 的径向剖面。

对象：一维链上的复合位错构型。
- 幅度场 A(x)=1-a0*exp(-(x-xA)^2/(2 rA^2))：核内幅度亏空。
- 相位场 alpha(x)=abg(x)*(1-lock(x))：lock 为锚核锁定权重，核内 alpha 归零（朝向钉齐）。
两种核型对照：
- lock 型（锚核锁定）：alpha 在核内被钉齐。
- kink 型（相位扭结）：alpha 在核内从 0 扭到 2*pi（模拟 FK kink 的相位扭曲）。
判据量：delta=1-|w|（含幅度序参量）、C=|z|^2（纯相位相干度）。
读数：核中心值与背景均值、Spearman 秩相关；a0=0 时验证 delta=1-sqrt(C)（恒真对照）。
本脚本为侦查级（零判据号）。
"""

import numpy as np


def window_mean(vals, i, M, N):
    half = M // 2
    lo = max(0, i - half)
    hi = min(N, i + half + 1)
    return vals[lo:hi].mean()


def profile(a0, M, sigma, kind, rA=3.0, ralpha=4.0, N=101, seed=7):
    rng = np.random.default_rng(seed)
    x = np.arange(N)
    abg = rng.uniform(-np.pi * sigma, np.pi * sigma, N)
    xc = N // 2
    if kind == "lock":
        lock = np.exp(-((x - xc) ** 2) / (2 * ralpha ** 2))
        alpha = abg * (1 - lock)
    else:  # kink: 相位在核内从 0 扭到 2*pi
        kink = 2 * np.pi / (1 + np.exp(-(x - xc) / 2.0))
        alpha = abg + kink
    amp = 1 - a0 * np.exp(-((x - xc) ** 2) / (2 * rA ** 2))
    w = np.array([window_mean(amp * np.exp(1j * alpha), i, M, N) for i in range(N)])
    z = np.array([window_mean(np.exp(1j * alpha), i, M, N) for i in range(N)])
    return x, 1 - np.abs(w), np.abs(z) ** 2, amp, alpha


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    N = 101
    xc = N // 2
    print("kind a0   M   center_delta bg_delta center_C bg_C  spearman  a0=0resid")
    for kind in ("lock", "kink"):
        for a0 in (0.0, 0.3, 0.6, 0.9):
            for M in (5, 9, 15):
                vals = []
                for seed in (7, 17, 27):
                    x, delta, C, amp, alpha = profile(a0, M, 1.2, kind, seed=seed)
                    bg = np.abs(x - xc) >= 20
                    vals.append((delta[xc], delta[bg].mean(), C[xc], C[bg].mean(), spearman(delta, C)))
                cd, bd, cc, bc, rho = np.mean(vals, axis=0)
                resid = float(np.max(np.abs(delta - (1 - np.sqrt(C))))) if a0 == 0 else float("nan")
                print(f"{kind:4s} {a0:3.1f} {M:3d} {cd:12.4f} {bd:8.4f} {cc:8.4f} {bc:8.4f} {rho:9.3f} {resid:8.1e}")
        print()


if __name__ == "__main__":
    main()
