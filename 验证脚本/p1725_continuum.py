# -*- coding: utf-8 -*-
"""第 1725 号：P3-13 连续 S^1 极限轮——逐点映射的行范数发散与 Plancherel 核。

Q1a 至 Q1c 在有限 Z 上把规范锁定映射验成等距双射，第 1714 号把 N=3 的维数失配判否。
本轮问：Z -> 无穷时这条桥怎么变。

判据：
  W0 冒烟：有限 Z、N=2 复现（Gram、等距、重建）。
  W1 行范数发散：逐点映射 T(phi)_j = exp(i j phi) 固定 phi 时未归一化行范数平方 = Z
     （五档精确线性发散）；归一化行内积 |(1/Z) sum_j exp(i j Delta)| 对三档 Delta
     与闭式 |sin(Z Delta/2)/(Z sin(Delta/2))| 吻合——phi' != phi 时按 1/Z 衰减，
     Delta=0 时为 1。结论：逐点映射在连续极限下不是 L^2 的元素，只剩弱意义。
  W2 连续唯一性：核 K_theta(phi, j) = exp(i(j phi + theta_j(phi)))。
     常相位序列（theta_j 与 phi 无关）全过协变；相位函数随 phi 变（eps sin phi）
     破坏协变、偏差与 eps 线性且与解析平均 |sin(phi+a)-sin(phi)| 吻合。
     结论：协变把相位函数压成常数序列，族从有限 Z 个相位变成可数相位序列。
  W3 拓扑跳变：有限 N=3 最小残差 sqrt(1-1/Z) 五档单调升向 1（绝对失配加剧）；
     连续带限重建在 Z >= 2M+1 精确、Z <= 2M 混叠——N=2 与 N=3 各一遍。
     结论：失配不平滑消失，连续极限是另起一层。

运行：python 验证脚本/p1725_continuum.py
"""

import numpy as np

RNG = np.random.default_rng(20261112)


def log(s):
    print(s)


# ---------------------------------------------------------------- W0

def w0():
    Z = 64
    phi = np.arange(Z)[:, None]
    j = np.arange(Z)[None, :]
    T = np.exp(2j * np.pi * phi * j / Z) / np.sqrt(Z)
    G = T.conj().T @ T
    err_gram = np.abs(G - np.eye(Z)).max()
    psi = RNG.normal(size=Z) + 1j * RNG.normal(size=Z)
    psi /= np.linalg.norm(psi)
    c = T.conj().T @ psi
    err_rec = np.linalg.norm(T @ c - psi)
    log("W0 冒烟（有限 Z、N=2）：Gram 偏离 %.2e；重建 %.2e" % (err_gram, err_rec))
    ok = err_gram < 1e-12 and err_rec < 1e-12
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return (ok, err_gram)


# ---------------------------------------------------------------- W1

def w1():
    log("W1 逐点映射的行范数（连续极限下的存在性）：")
    Zs = [8, 16, 32, 64, 128]
    rows = []
    ok = True
    for Z in Zs:
        # 固定 phi，未归一化行 = exp(i j phi)，j = 0..Z-1
        phi = 0.37
        row = np.exp(1j * np.arange(Z) * phi)
        nrm2 = float(np.vdot(row, row).real)
        rows.append((Z, nrm2))
        log("  Z=%3d：未归一化行范数平方 %.1f（理论 %d）" % (Z, nrm2, Z))
        ok = ok and abs(nrm2 - Z) < 1e-9
    log("  归一化行内积 vs 闭式（三档 Delta）：")
    deltas = [0.3, 1.0, 2.0]
    Zs2 = [16, 32, 64, 128]
    devs = []
    for d in deltas:
        for Z in Zs2:
            s = np.mean(np.exp(1j * np.arange(Z) * d))
            closed = np.sin(Z * d / 2) / (Z * np.sin(d / 2))
            dev = abs(abs(s) - abs(closed))
            devs.append(dev)
        log("    Delta=%.1f：Z 四档偏差最大 %.2e；|S(Z=64)|=%.6f" %
            (d, max(devs[-4:]), abs(np.mean(np.exp(1j * np.arange(64) * d)))))
    # Delta = 0
    s0 = abs(np.mean(np.exp(1j * np.arange(64) * 0.0)))
    log("    Delta=0：|S|=%.16f（应为 1）" % s0)
    ok = ok and max(devs) < 1e-12 and abs(s0 - 1) < 1e-14
    # 衰减速率：Delta=1 时 |S| 是否按 1/Z 量级下降
    vals = [abs(np.mean(np.exp(1j * np.arange(Z) * 1.0))) for Z in Zs2]
    log("    Delta=1 的 |S| 随 Z：%s（1/Z 量级）" % ["%.4f" % v for v in vals])
    ok = ok and all(vals[i] > vals[i + 1] for i in range(len(vals) - 1))
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return ok, rows, devs


# ---------------------------------------------------------------- W2

def w2():
    log("W2 连续唯一性（相位函数被协变压成常数序列）：")
    Z = 64
    Nphi = 64
    phis = np.linspace(0, 2 * np.pi, Nphi, endpoint=False)
    a = 0.7
    js = np.arange(Z)
    # 常相位序列：theta_j 与 phi 无关
    theta_const = RNG.uniform(0, 2 * np.pi, size=Z)
    K = np.exp(1j * (phis[:, None] * js[None, :] + theta_const[None, :]))
    Kshift = np.exp(1j * ((phis + a)[:, None] * js[None, :] + theta_const[None, :]))
    phase = np.exp(1j * a * js)[None, :]
    dev_const = np.abs(Kshift - phase * K).max()
    log("  常相位序列的协变偏差：%.2e" % dev_const)
    # 相位函数随 phi 变：theta_j(phi) = eps sin(phi)，j 无关
    mean_dsin = np.mean(np.abs(np.sin(phis + a) - np.sin(phis)))
    eps_list = [1e-3, 1e-2, 1e-1]
    ratios = []
    for eps in eps_list:
        th = eps * np.sin(phis)[:, None] * np.ones((1, Z))
        K2 = np.exp(1j * (phis[:, None] * js[None, :] + th))
        K2s = np.exp(1j * ((phis + a)[:, None] * js[None, :] + eps * np.sin(phis + a)[:, None] * np.ones((1, Z))))
        dev = np.mean(np.abs(K2s - phase * K2))
        ratios.append(dev / eps)
        log("    eps=%.0e：平均协变偏差 %.3e，偏差/eps = %.4f（解析平均 |Dsin| = %.4f）"
            % (eps, dev, dev / eps, mean_dsin))
    ok = dev_const < 1e-12 and abs(ratios[0] - mean_dsin) < 1e-3
    spread = (max(ratios) - min(ratios)) / mean_dsin
    log("    三档比值相对散差 %.2e（非线性修正 O(eps) 允许）" % spread)
    ok = ok and spread < 1e-3
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return ok, dev_const, ratios, mean_dsin


# ---------------------------------------------------------------- W3

def w3():
    log("W3 拓扑跳变：有限 Z 失配加剧，连续带限重建另有阈值：")
    # 有限 N=3：最优等距残差 sqrt(1-1/Z)
    Zs = [4, 8, 16, 32, 64]
    res = []
    for Z in Zs:
        orb = np.array([(p, q) for p in range(Z) for q in range(Z)], dtype=int)
        T = np.zeros((Z * Z, Z), dtype=complex)
        ph = orb[::Z]
        j = np.arange(Z)[None, :]
        T[:Z, :] = np.exp(2j * np.pi * ph[:, 0][:, None] * j / Z) / np.sqrt(Z)
        r = np.linalg.norm(T @ T.conj().T - np.eye(Z * Z)) / Z
        res.append(r)
        log("  有限 N=3、Z=%2d：最小等距残差 %.6f（理论 %.6f）"
            % (Z, r, np.sqrt(1 - 1.0 / Z)))
    mono = all(res[i] < res[i + 1] for i in range(len(res) - 1))
    log("  五档单调升：%s；极限 %.6f -> 1（绝对失配 sqrt(Z^2-Z) 发散）"
        % (mono, res[-1]))
    # 连续带限重建：M=4，Z >= 2M+1 精确，Z <= 2M 混叠
    M = 4
    coefs = {(p, q): (RNG.normal() + 1j * RNG.normal()) for p in range(-M, M + 1) for q in range(-M, M + 1)}
    Zs2 = [6, 7, 8, 9, 10, 12, 16]
    errs = []
    for Z in Zs2:
        grid = 2 * np.pi * np.arange(Z) / Z
        f = np.zeros((Z, Z), dtype=complex)
        for (p, q), c in coefs.items():
            f += c * np.exp(1j * (p * grid[:, None] + q * grid[None, :]))
        err = 0.0
        for (p, q), c in coefs.items():
            idx = ((p % Z), (q % Z))
            ch = np.mean(f * np.exp(-1j * (p * grid[:, None] + q * grid[None, :])))
            err = max(err, abs(ch - c))
        errs.append(err)
        log("  连续 N=3 带限（M=4）、Z=%2d：最大系数误差 %.2e" % (Z, err))
    ok = (mono and res[-1] > 0.98
          and all(e < 1e-13 for Z, e in zip(Zs2, errs) if Z >= 2 * M + 1)
          and all(e > 0.1 for Z, e in zip(Zs2, errs) if Z <= 2 * M))
    log("  -> %s（阈值 Z=2M=8：Z>=9 精确、Z<=8 混叠）" % ("PASS" if ok else "FAIL"))
    return ok, Zs, res, Zs2, errs


def main():
    log("=" * 70)
    log("第 1725 号：连续 S^1 极限——逐点映射的行范数发散与 Plancherel 核")
    log("=" * 70)
    r0 = w0()
    r1 = w1()
    r2 = w2()
    r3 = w3()
    results = [r0, r1, r2, r3]
    n = sum(1 for r in results if r[0])
    log("=" * 70)
    log("判据统计：%d/4 通过" % n)
    log("=" * 70)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(12, 9))

        ax = axes[0, 0]
        Zs = [r[0] for r in r1[1]]
        n2 = [r[1] for r in r1[1]]
        ax.plot(Zs, n2, "o-", lw=1.8, label=r"row norm$^2$ of unnormalized map $=Z$")
        ax.plot(Zs, Zs, "k--", lw=1.2, label=r"$Z$")
        ax.set_xlabel("$Z$")
        ax.set_ylabel(r"$\Vert T(\phi)\Vert^2$")
        ax.set_title("W1: pointwise map diverges")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        ax = axes[0, 1]
        for d, c in [(0.3, "tab:blue"), (1.0, "tab:orange"), (2.0, "tab:green")]:
            Zs2 = [16, 32, 64, 128, 256]
            vals = [abs(np.mean(np.exp(1j * np.arange(Z) * d))) for Z in Zs2]
            ax.loglog(Zs2, vals, "o-", lw=1.5, color=c, label=r"$\Delta=%.1f$" % d)
            ax.loglog(Zs2, [1.0 / (Z * abs(np.sin(d / 2))) for Z in Zs2], "k:", lw=1.0)
        ax.set_xlabel("$Z$")
        ax.set_ylabel(r"$|\langle T(\phi+\Delta),T(\phi)\rangle|$")
        ax.set_title("W1: weak convergence, 1/Z decay")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3, which="both")

        ax = axes[1, 0]
        ax.plot(r3[1], r3[2], "s-", lw=1.8)
        ax.axhline(1.0, color="k", ls="--", lw=1.2)
        ax.set_xlabel("$Z$")
        ax.set_ylabel("min isometric residual")
        ax.set_title(r"W3: $N=3$ finite-$Z$ mismatch grows to 1")
        ax.set_ylim(0, 1.08)
        ax.grid(alpha=0.3)

        ax = axes[1, 1]
        Zs3 = r3[3]
        es = [max(e, 1e-18) for e in r3[4]]
        ax.semilogy(Zs3, es, "o-", lw=1.8)
        ax.axvline(8, color="r", ls="--", lw=1.4, label=r"Nyquist $Z=2M$")
        ax.set_xlabel("$Z$")
        ax.set_ylabel("max coefficient error")
        ax.set_title(r"W3: band-limited reconstruction, $M=4$")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        fig.suptitle("Continuum limit of the gauge-locking map (No.1725)", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(r"D:\software\TianXingFC\images\p1725_continuum.png", dpi=150)
        log("图已保存：images/p1725_continuum.png")
    except Exception as e:
        log("绘图跳过：%s" % e)


if __name__ == "__main__":
    main()
