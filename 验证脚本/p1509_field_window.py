# -*- coding: utf-8 -*-
"""第 1509 号判据脚本：场层的窗口因子（一维）。

W1-W6 判固定窗口内场平均的相对方差：对离散精确和式、长窗/短窗标度、T 轴、全环接口、注入率标度。
运行：python 验证脚本/p1509_field_window.py
"""
import os
import sys
import numpy as np

M = 32
D = 0.02
KAP = 1.0
DT = 0.01
NU = 3.2
T = 40.0
R = 200
NB = (1, 2, 4, 8, 16, 32)
SEED_OFF = int(os.environ.get("SEED_OFF", "0"))


def theory(nB, nu=NU):
    """窗口平均相对方差的离散精确式。"""
    a = 1.0 / M
    k = 2.0 * np.pi * np.arange(M) / M
    kd2 = 4.0 * np.sin(k / 2.0) ** 2 / a ** 2
    lam = 1.0 - DT * (KAP + D * kd2)
    sig = (nu / M) / (1.0 - lam ** 2)
    jj = np.arange(nB)
    W = np.array([np.sum(np.exp(-2j * np.pi * kk * jj / M)) for kk in range(M)])
    var = np.sum(sig * np.abs(W) ** 2) / (nB ** 2 * M)
    mean = nu / (M * KAP * DT)
    return float(var / mean ** 2)


def w_full_theory(nu=NU):
    """1499 的全环闭式。"""
    return KAP * DT / (nu * (2.0 - KAP * DT))


def simulate(rng, Ttot, Rr, nu=NU):
    """返回五档窗口的相对方差。"""
    K = int(round(Ttot / DT))
    burn = K // 10
    n = len(NB)
    s1 = [0.0] * n
    s2 = [0.0] * n
    cnt = 0
    a2 = 1.0 / (1.0 / M) ** 2
    for _ in range(Rr):
        rho = np.zeros(M)
        for i in range(K):
            lap = np.roll(rho, 1) + np.roll(rho, -1) - 2.0 * rho
            rho = rho + DT * (D * lap * a2 - KAP * rho)
            kk = rng.poisson(nu)
            if kk > 0:
                np.add.at(rho, rng.integers(0, M, size=kk), 1.0)
            if i >= burn:
                cs = np.cumsum(rho)
                for j, nb in enumerate(NB):
                    v = cs[nb - 1] / nb
                    s1[j] += v
                    s2[j] += v * v
        cnt += K - burn
    out = []
    for j in range(n):
        m = s1[j] / cnt
        out.append((s2[j] / cnt - m * m) / (m * m))
    return out


def plot(pred, got, g80, g_half):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    nb = np.array(NB, dtype=float)

    ax = axes[0]
    ax.loglog(nb, pred, "k-", lw=1.2, label="discrete exact")
    ax.loglog(nb, got, "o", ms=5, label="simulation")
    ax.set_xlabel("window size $n_B$ (cells)")
    ax.set_ylabel(r"$\mathrm{Var}[\bar\rho_B]/\bar\rho^2$")
    ax.set_title("(a) field-layer window variance")
    ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=0.25)

    ax = axes[1]
    ax.loglog(nb, np.array(got) / got[-1], "o-", ms=5, label=r"$T=40$")
    ax.loglog(nb, np.array(g80) / g80[-1], "s--", ms=4, mfc="none", label=r"$T=80$")
    ax.loglog(nb, np.array(g_half) / g_half[-1], "^:", ms=4, mfc="none",
              label=r"$\nu/2$, normalized")
    ax.set_xlabel("window size $n_B$ (cells)")
    ax.set_ylabel(r"relvar / relvar$(n_B=32)$")
    ax.set_title("(b) $T$-independence and $1/\\nu$ scaling")
    ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig("images/p1509_field_window.png", dpi=150)
    print("figure saved: images/p1509_field_window.png")


def main():
    rng = np.random.default_rng(1509 + SEED_OFF)
    print("[cfg] M=%d D=%g kappa=%g dt=%g nu=%g T=%g R=%d SEED_OFF=%d"
          % (M, D, KAP, DT, NU, T, R, SEED_OFF))

    pred = [theory(nb) for nb in NB]
    for nb, p in zip(NB, pred):
        print("[pred] nB=%2d  relvar=%.4e" % (nb, p))

    got = simulate(rng, T, R)
    for nb, g, p in zip(NB, got, pred):
        print("[sim ] nB=%2d  relvar=%.4e  pred=%.4e  dev=%.2f%%"
              % (nb, g, p, abs(g / p - 1) * 100))

    # W1
    w1 = max(abs(g / p - 1) for g, p in zip(got, pred))
    print("[W1] 五档最大相对偏差 %.2f%%  对 8%%" % (w1 * 100))

    # W2 长窗三点斜率（8/16/32 格，log-log）
    sl = float(np.log(got[5] / got[3]) / np.log(4.0))
    slp = float(np.log(pred[5] / pred[3]) / np.log(4.0))
    print("[W2] nB=8..32 的 log-log 斜率 %.4f（pred %.4f）判 [-0.75,-0.35]" % (sl, slp))

    # W3 单格与全环的比
    r3 = got[0] / got[5]
    print("[W3] nB=1/32 读数比 %.4f（pred %.4f）" % (r3, pred[0] / pred[5]))

    # W4 T 轴
    g80 = simulate(rng, 2.0 * T, R // 2)
    w4 = max(abs(a / b - 1) for a, b in zip(g80, got))
    print("[W4] T=80 与 T=40 的五档最大偏差 %.2f%%  对 5%%" % (w4 * 100))

    # W5 全环对 1499
    w5 = abs(got[5] / w_full_theory() - 1)
    print("[W5] 全环 %.4e 对 1499 闭式 %.4e 偏 %.2f%%" % (got[5], w_full_theory(), w5 * 100))

    # W6 注入率减半：relvar 反比于 nu
    g_half = simulate(rng, T, R // 2, nu=NU / 2.0)
    r6 = got[3] / g_half[3]
    print("[W6] nu 减半的 relvar 比 %.4f（nB=16）对 0.5（relvar ~ 1/nu）" % r6)

    print("[verdict] W1 %s  W2 %s  W3 %s  W4 %s  W5 %s  W6 %s"
          % tuple("PASS" if ok else "FAIL" for ok in
                  (w1 < 0.08, -0.75 < sl < -0.35, abs(r3 / (pred[0] / pred[5]) - 1) < 0.10,
                   w4 < 0.05, w5 < 0.05, abs(r6 * 2.0 - 1) < 0.10)))

    if "--plot" in sys.argv:
        plot(pred, got, g80, g_half)


if __name__ == "__main__":
    main()
