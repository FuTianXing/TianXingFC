# -*- coding: utf-8 -*-
"""kink 算符化的拓扑荷投影：把模式展开的基底从 phi 换成 psi = exp(i phi) - 1

背景：第 882 号把 kink 的 <N> ∝ L 拆成两段——真空基准直流项 pi^2 L/2（可精确减掉）
与非零模的红外尾（剩余 5.0L，仍线性）。剩余那段的来源不是 kink 太胖，而是 phi 是
非紧致变量：phi 在两端取 0 与 2pi 两个相位等价的真空，模式展开把「两端的常数偏移」
读成了激发，于是 sum_k omega_k |tilde phi_k|^2 / (2L) 拿到 1/k^2 的红外尾。

投影：sine-Gordon 的 phi 是紧致场（phi ~ phi + 2pi），其上的算符代数应作用在周期化变量
    psi(x) = exp(i phi(x)) - 1
上。psi 在两端都趋于 0，无常数偏移，Fourier 谱局域化。

判据：
    P1 直流项解析对照：int (exp(i phi) - 1) dx = -4，三档 L 都须给出 -4
    P2 粒子数收敛：<N>_psi 三档 L 相对展宽 < 10%，而 <N>_phi 线性发散
    P3 恒真对照：真空 psi = 0 时 <N>_psi = 0 精确
    P4 小振幅一致性：phi0 小时两读数之比单调趋 1（线性化极限 exp(i phi) - 1 ~ i phi）
    P5 无拓扑荷对照：sech 脉冲上两读数同阶（比值在 [0.3, 3]），kink 上比值差两个量级
模型口径沿用第 863 号：omega_k = sqrt(1 + (2 sin(k a / 2) / a)^2)。
运行：python 验证脚本/kink_operator_projection.py
"""
import numpy as np

A = 0.05


def make_grid(L, a):
    N = int(round(L / a))
    x = (np.arange(N) - (N - 1) / 2.0) * a
    return x, N


def omega_of(N, a, L):
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=a)
    return np.sqrt(1.0 + (2.0 * np.sin(k * a / 2.0) / a) ** 2), k


def nbar(field, a, L):
    """同一读数式作用于任意复场：<N> = sum_k omega_k |tilde f_k|^2 / (2L)。"""
    N = len(field)
    om, k = omega_of(N, a, L)
    f2 = np.abs(a * np.fft.fft(field)) ** 2
    return (om * f2).sum() / (2.0 * L)


def tilt(field, a, L):
    """直流分量：a * sum_j f_j，即 tilde f_0。"""
    return a * field.sum()


def kink(L, N):
    x, _ = make_grid(L, A)
    return 4.0 * np.arctan(np.exp(x))


def sech_pulse(L, N, amp=1.0):
    x, _ = make_grid(L, A)
    return amp / np.cosh(x)


def psi_of(phi):
    return np.exp(1j * phi) - 1.0


def P1():
    rows = []
    for L in (32.0, 64.0, 128.0):
        N = int(round(L / A))
        ph = kink(L, N)
        d = tilt(psi_of(ph), A, L)
        rows.append((L, d.real, d.imag))
    ok = all(abs(r[1] + 4.0) < 1e-4 and abs(r[2]) < 1e-4 for r in rows)
    return ok, rows


def P2():
    rows = []
    for L in (32.0, 64.0, 128.0):
        N = int(round(L / A))
        ph = kink(L, N)
        np_psi = nbar(psi_of(ph), A, L)
        np_phi = nbar(ph - ph.mean(), A, L)
        rows.append((L, np_psi, np_phi))
    nps = np.array([r[1] for r in rows])
    npp = np.array([r[2] for r in rows])
    spread_psi = (nps.max() - nps.min()) / nps.mean()
    ratio_phi = (npp[2] - npp[1]) / (npp[1] - npp[0])
    return spread_psi < 0.10, abs(ratio_phi - 2.0) < 0.05, spread_psi, ratio_phi, rows


def P3():
    L, N = 64.0, 1280
    ph = np.zeros(N)
    val = nbar(psi_of(ph), A, L)
    return abs(val) < 1e-14, val


def P4():
    """线性化极限：两读数之比应随振幅减小趋 1。"""
    L, N = 64.0, 1280
    rows = []
    for amp in (0.5, 0.2, 0.05, 0.01):
        ph = amp * np.cos(2.0 * np.pi * np.arange(N) / N)
        a_psi = nbar(psi_of(ph), A, L)
        a_phi = nbar(ph, A, L)
        rows.append((amp, a_psi / a_phi if a_phi > 0 else np.nan))
    vals = np.array([r[1] for r in rows])
    mono = bool((np.abs(vals - 1.0)[1:] < np.abs(vals - 1.0)[:-1]).all())
    ok = mono and abs(vals[-1] - 1.0) < 1e-3
    return ok, mono, rows


def P5():
    L, N = 64.0, 1280
    ph_sech = sech_pulse(L, N, 1.0)
    r_sech = nbar(psi_of(ph_sech), A, L) / nbar(ph_sech, A, L)
    ph_kink = kink(L, N)
    r_kink = nbar(psi_of(ph_kink), A, L) / nbar(ph_kink - ph_kink.mean(), A, L)
    ok = 0.3 < r_sech < 3.0 and r_kink < 0.1
    return ok, r_sech, r_kink


def make_figure(P2rows, P4rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 3.6))
    Ls = [r[0] for r in P2rows]
    ax[0].plot(Ls, [r[2] for r in P2rows], "o-", label="<N>_phi (non-compact)")
    ax[0].plot(Ls, [r[1] for r in P2rows], "s-", label="<N>_psi (compact)")
    ax[0].set_xlabel("L")
    ax[0].set_ylabel("<N>")
    ax[0].set_yscale("log")
    ax[0].legend(fontsize=7)
    amps = np.array([r[0] for r in P4rows])
    ratios = np.array([r[1] for r in P4rows])
    ax[1].semilogx(amps, ratios, "o-")
    ax[1].axhline(1.0, color="0.6", ls="--", lw=0.8)
    ax[1].set_xlabel("amplitude phi0")
    ax[1].set_ylabel("<N>_psi / <N>_phi")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ok1, rows1 = P1()
    ok2a, ok2b, spread_psi, ratio_phi, rows2 = P2()
    ok3, val3 = P3()
    ok4, mono4, rows4 = P4()
    ok5, r_sech, r_kink = P5()

    print("P1 直流项 = -4：", "PASS" if ok1 else "FAIL")
    for L, re, im in rows1:
        print("    L=%.0f  Re=%+.10f  Im=%+.2e" % (L, re, im))
    print("P2 <N>_psi 收敛：", "PASS" if ok2a else "FAIL",
          "| 三档相对展宽 %.4f" % spread_psi)
    print("P2 <N>_phi 线性发散（对照）：", "PASS" if ok2b else "FAIL",
          "| 差分比 %.4f" % ratio_phi)
    for L, nps, npp in rows2:
        print("    L=%.0f  <N>_psi=%.6f  <N>_phi=%.4f  比值 %.5f"
              % (L, nps, npp, nps / npp))
    print("P3 真空恒真对照：", "PASS" if ok3 else "FAIL", "| <N>_psi=%.3e" % val3)
    print("P4 小振幅趋一：", "PASS" if ok4 else "FAIL",
          "| 单调 %s" % ("是" if mono4 else "否"))
    for amp, r in rows4:
        print("    phi0=%.2f  比值=%.8f  偏离 1 的量 %.2e" % (amp, r, abs(r - 1.0)))
    print("P5 无拓扑荷对照：", "PASS" if ok5 else "FAIL",
          "| sech 比值 %.4f（同阶）  kink 比值 %.5f（差两个量级）" % (r_sech, r_kink))

    ok = ok1 and ok2a and ok2b and ok3 and ok4 and ok5
    make_figure(rows2, rows4, "images/p888_kink_projection.png")
    print("图 -> images/p888_kink_projection.png")
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
