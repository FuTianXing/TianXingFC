# -*- coding: utf-8 -*-
"""第 1503 号判据脚本：连续极限的三维推广。

D1-D5 判确定性误差的三维形式（C1 的取向依赖），S1-S4 判窗口方差的覆盖率形式。
运行：python 验证脚本/p1503_3d_continuum.py
"""
import os
import sys
import numpy as np

D = 1.0
KAP = 1.0
SEED_OFF = int(os.environ.get("SEED_OFF", "0"))
R = 2000


# ---------- 确定性侧 ----------

def k_phys(n):
    """物理波矢平方（L=1）。"""
    n = np.asarray(n, dtype=float)
    return float(np.sum((2.0 * np.pi * n) ** 2))


def kd2(M, n):
    """七点离散 Laplacian 的本征值（带符号，取正为 -lap 的本征值）。"""
    ka = 2.0 * np.pi * np.asarray(n, dtype=float) / M
    return float(4.0 * M * M * np.sum(np.sin(ka / 2.0) ** 2))


def cos_field(M, n):
    c = np.arange(M) / M
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    return np.cos(2.0 * np.pi * (n[0] * X + n[1] * Y + n[2] * Z))


def pair(M, n):
    """返回 (源, 连续解, 离散解, 模态数)。"""
    s = cos_field(M, n)
    sh = np.fft.fftn(s)
    nz = int(np.count_nonzero(np.abs(sh) > 1e-9 * np.abs(sh).max()))
    k2 = k_phys(n)
    kd = kd2(M, n)
    rc = np.fft.ifftn(sh / (KAP + D * k2)).real
    rd = np.fft.ifftn(sh / (KAP + D * kd)).real
    return s, rc, rd, nz


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def dev_ratio(M, n):
    """偏差 RMS 与连续解 RMS 之比。"""
    _, rc, rd, _ = pair(M, n)
    return rms(rd - rc) / rms(rc)


def judge_d():
    out = {}

    # D4 恒真：均匀源
    _, rc0, rd0, nz0 = pair(32, (0, 0, 0))
    out["D4"] = (float(np.max(np.abs(rd0 - rc0))), nz0)

    # D1 三档 M 的 a^2 收敛
    d1 = {}
    for M in (32, 64, 128):
        d1[M] = dev_ratio(M, (1, 1, 0))
    out["D1"] = (d1[32] / d1[64], d1[64] / d1[128], d1[32], d1[128])

    # D2 首项闭式（M=64，n=(3,4,0)）
    M = 64
    n2 = (3, 4, 0)
    s2, rc, rd, nz2 = pair(M, n2)
    a2 = (1.0 / M) ** 2
    kv = 2.0 * np.pi * np.asarray(n2, dtype=float)
    s4 = float(np.sum(kv ** 4))
    K = KAP + D * k_phys(n2)
    pred = D * a2 * s4 / (12.0 * K ** 2)
    # C1 按源振幅归一，故用 rms(s) 而非 rms(rho_c)
    out["D2"] = (rms(rd - rc) / (rms(s2) * pred), pred, nz2)

    # D3 各向异性：同 k^2、不同 sum k_i^4
    _, rcA, rdA, _ = pair(M, (5, 0, 0))
    _, rcB, rdB, _ = pair(M, (3, 4, 0))
    ratio = rms(rdA - rcA) / rms(rdB - rcB)
    out["D3"] = (ratio, 625.0 / 337.0, rms(rcA) / rms(rcB))

    # D5 迭代稳态与 FFT 解
    M5, D5v, dt, T = 16, 1e-2, 0.05, 25.0
    n5 = (3, 4, 0)
    s5 = cos_field(M5, n5)
    a2b = (1.0 / M5) ** 2
    rho = np.zeros((M5, M5, M5))
    steps = int(round(T / dt))
    for _ in range(steps):
        lap = (np.roll(rho, 1, 0) + np.roll(rho, -1, 0)
               + np.roll(rho, 1, 1) + np.roll(rho, -1, 1)
               + np.roll(rho, 1, 2) + np.roll(rho, -1, 2) - 6.0 * rho) / a2b
        rho += dt * (D5v * lap - KAP * rho + s5)
    sh = np.fft.fftn(s5)
    rd5 = np.fft.ifftn(sh / (KAP + D5v * kd2(M5, n5))).real
    out["D5"] = (float(np.max(np.abs(rho - rd5)) / np.max(np.abs(rd5))), steps)
    return out


# ---------- 统计侧 ----------

def stat_block(M, s, ws, N, rng):
    """一轮：返回各 w 档的窗口点数 S。"""
    Kb = M // s
    idx = rng.integers(0, M, size=(N, 3))
    b = (idx[:, 0] // s) * Kb * Kb + (idx[:, 1] // s) * Kb + (idx[:, 2] // s)
    cnt = np.bincount(b, minlength=Kb ** 3)
    cum = np.cumsum(cnt)
    return np.array([float(cum[w - 1]) for w in ws])


def reading(S):
    """窗口相对方差 Var/mean^2。"""
    return float(np.var(S, ddof=1) / np.mean(S) ** 2)


def judge_s():
    out = {}
    rng = np.random.default_rng(1503 + SEED_OFF)
    Ms, sb = 32, 8
    ws = [1, 8, 64]
    Ns = [40000, 160000, 640000]
    tabs = {}
    for N in Ns:
        S = np.zeros((len(ws), R))
        for r in range(R):
            S[:, r] = stat_block(Ms, sb, ws, N, rng)
        tabs[N] = [reading(S[j]) for j in range(len(ws))]
    out["S1"] = (tabs, ws, [w / 64.0 for w in ws])
    out["S2"] = (tabs[40000][2], tabs[640000][2])

    # S3：w=1 档的 N 标度，判三档 N*Var/mean^2 的极差（斜率作读数不作判据）
    y = np.array([tabs[N][0] * N for N in Ns], dtype=float)
    x = np.log(np.array(Ns, dtype=float))
    slope = float(np.polyfit(x, np.log(np.array([tabs[N][0] for N in Ns])), 1)[0])
    spread = float((y.max() - y.min()) / y.mean())
    out["S3"] = (slope, spread, y)

    # S4：s=16, w=4, phi=1/2
    S4 = np.zeros(R)
    for r in range(R):
        S4[r] = stat_block(Ms, 16, [4], 40000, rng)[0]
    out["S4"] = (reading(S4), 1.0 / 40000.0)
    return out


def plot(d, s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9))

    # (a) 三个模态的偏差按 a^2 收敛
    ax = axes[0]
    Ms = [16, 24, 32, 48, 64, 96, 128]
    a2 = [(1.0 / M) ** 2 for M in Ms]
    styles = [("o", "-", (1, 1, 0), "n=(1,1,0), $\\Sigma_4/k^4=1$"),
              ("s", "-", (3, 4, 0), "n=(3,4,0), $\\Sigma_4/k^4=0.539$"),
              ("^", "-", (5, 0, 0), "n=(5,0,0), $\\Sigma_4/k^4=1$")]
    for mk, ls, n, lab in styles:
        dd = [dev_ratio(M, n) for M in Ms]
        ax.loglog(a2, dd, mk + ls, ms=4, lw=1.2, label=lab)
    ref = [d["D1"][3] * (x / a2[-1]) for x in a2]
    ax.loglog(a2, ref, "k--", lw=0.9, label="$a^2$ reference")
    ax.set_xlabel("$a^2$")
    ax.set_ylabel(r"$\mathrm{RMS}(\rho_d-\rho_c)/\mathrm{RMS}(\rho_c)$")
    ax.set_title("(a) deterministic error, 3D")
    ax.legend(fontsize=6.5, loc="upper left")
    ax.grid(True, which="both", alpha=0.25)

    # (b) 覆盖率标度
    ax = axes[1]
    tabs, ws, phis = s["S1"]
    for N, mk in ((40000, "o"), (160000, "s"), (640000, "^")):
        xs, ys = [], []
        for j, w in enumerate(ws):
            if phis[j] >= 1.0:
                continue
            xs.append(phis[j])
            ys.append(N * phis[j] * tabs[N][j])
        ax.plot(xs, ys, mk, ms=5, label="N=%d" % N)
    # S4 点
    ax.plot([0.5], [40000 * 0.5 * s["S4"][0]], "D", ms=5, mfc="none", label="N=4e4, cube s=16")
    xs = [0.0, 1.0 / 64.0, 1.0 / 8.0, 0.5, 1.0]
    ax.plot(xs[:-1], [1.0 - x for x in xs[:-1]], "k--", lw=0.9, label="$1-\\phi$")
    ax.set_xlabel(r"coverage fraction $\phi=w\ell^3$")
    ax.set_ylabel(r"$N\phi\,\mathrm{Var}[S]/\mathbb{E}[S]^2$")
    ax.set_title("(b) window variance, universal variable")
    ax.set_xticks([1.0 / 64.0, 1.0 / 8.0, 0.5])
    ax.set_xticklabels(["1/64", "1/8", "1/2"])
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(0.45, 1.02)
    ax.legend(fontsize=6.5, loc="lower left")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig("images/p1503_3d_continuum.png", dpi=150)
    print("figure saved: images/p1503_3d_continuum.png")


def main():
    print("[cfg] D=%.1f kappa=%.1f R=%d SEED_OFF=%d" % (D, KAP, R, SEED_OFF))
    d = judge_d()
    print("[D4] 均匀源 max|rho_d-rho_c| = %.3e  模态数=%d" % (d["D4"][0], d["D4"][1]))
    print("[D1] 比值 %.4f / %.4f  对 4（偏差 %.2f%% / %.2f%%）"
          % (d["D1"][0], d["D1"][1], abs(d["D1"][0] / 4 - 1) * 100, abs(d["D1"][1] / 4 - 1) * 100))
    print("[D1] 绝对读数 a=1/32: %.4e  a=1/128: %.4e" % (d["D1"][2], d["D1"][3]))
    print("[D2] R = %.6f  对 1（偏差 %.3f%%）pred=%.3e 模态数=%d"
          % (d["D2"][0], abs(d["D2"][0] - 1) * 100, d["D2"][1], d["D2"][2]))
    print("[D3] 比值 %.6f  对 %.6f（偏差 %.2f%%）rc 比 %.6f"
          % (d["D3"][0], d["D3"][1], abs(d["D3"][0] / d["D3"][1] - 1) * 100, d["D3"][2]))
    print("[D5] 迭代-FFT 最大相对差 %.3e  步数=%d" % (d["D5"][0], d["D5"][1]))

    s = judge_s()
    tabs, ws, phis = s["S1"]
    for N in (40000, 160000, 640000):
        line = []
        for j, w in enumerate(ws):
            pred = (1.0 - phis[j]) / (N * phis[j]) if phis[j] < 1 else 0.0
            got = tabs[N][j]
            rel = abs(got - pred) / pred if pred > 0 else abs(got)
            line.append("w=%d: %.4e/%.4e(%.2f%%)" % (w, got, pred, rel * 100))
        print("[S1] N=%6d " % N + "  ".join(line))
    print("[S2] 全环方差 w=64: N=4e4 %.2e  N=6.4e5 %.2e" % (s["S2"][0], s["S2"][1]))
    print("[S3] N 斜率 %.4f（读数）  N*Var/mean^2 极差 %.2f%% 三档 %s"
          % (s["S3"][0], s["S3"][1] * 100, " ".join("%.2f" % v for v in s["S3"][2])))
    print("[S4] s=16 w=4 phi=1/2: %.4e  对 1/N=%.4e（偏差 %.2f%%）"
          % (s["S4"][0], s["S4"][1], abs(s["S4"][0] / s["S4"][1] - 1) * 100))

    if "--plot" in sys.argv:
        plot(d, s)


if __name__ == "__main__":
    main()
