# -*- coding: utf-8 -*-
"""eta 读数式的定义层比对（判据第 882 号）

背景：第 877 号把 eta 定为「相位通道的相干振幅」，第 690 号给的是
    eta(t,L) = L^(-1/2) (1 + 2 Gamma t)^(-1/2),  L = 1/p_vac
其平方 eta^2 = p_vac 是真空（相干）份额，属份额/层数一侧。同一个记号被
赋予了两个通道的含义。第 877 号第四节把「eta 的可操作读数式」列为执行前置，
本脚本就是这一步：在 sine-Gordon 已知解上同时测两类读数，判它们能否互换。

两类读数（对象类型前置：判的是「读数类」不是某个具体实现）：
    R1 相位相干度   eta_ph = |<exp(i phi)>|
    R2 份额类读数   任何只依赖 <N> 的单调递减函数；以 <N> 本身表征

判据：
    D1 常数相位盲性（含非均匀恒真对照）
    D2 单模解析对照 eta_ph = |J0(phi0)|
    D3 非单调结构（决定性）：|J0| 双零点 vs <N> 严格单调
    D4 模式分配依赖：总粒子数固定而 eta_ph 变
    D5 拓扑背景分裂：eta_ph = 1 - 4/L 收敛，而 <N> 线性发散

模型口径沿用第 863 号：omega_k = sqrt(1 + (2 sin(k a / 2) / a)^2)，质量 1。
运行：python 验证脚本/eta_readout_definition.py
"""
import numpy as np
from scipy.special import jv

OUT = "验证脚本"
A = 0.05


def make_grid(L, a):
    N = int(round(L / a))
    x = (np.arange(N) - (N - 1) / 2.0) * a
    return x, N


def omega_of(N, a, L):
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=a)
    return np.sqrt(1.0 + (2.0 * np.sin(k * a / 2.0) / a) ** 2), k


def eta_phase(phi):
    """R1：相位相干度，取复平均。实部带符号（相位翻转可读），模为常规读数。"""
    m = np.mean(np.exp(1j * phi))
    return m


def nbar(phi, a, L):
    """R2 的载体：静态场的平均粒子数 <N> = sum(omega |ph_k|^2) / (2L)。"""
    N = len(phi)
    om, k = omega_of(N, a, L)
    ph2 = np.abs(a * np.fft.fft(phi)) ** 2
    return (om * ph2).sum() / (2.0 * L)


def single_mode(L, N, m, amp):
    x, _ = make_grid(L, A)
    return amp * np.cos(2.0 * np.pi * m * np.arange(N) / N)


def kink(L, N):
    x, _ = make_grid(L, A)
    return 4.0 * np.arctan(np.exp(x))


def D1():
    """真空基准与相位周期性。eta_ph 对常数相位全盲（含平移 2pi），份额读数
    <N> 则按 c^2 L / 2 随基准真空的位置增长。两条读数对「把哪个真空当零」
    的反应完全不同，这正是 kink 上 <N> 发散的同一根源。"""
    L, N = 64.0, 1280
    rows = []
    for c in (0.0, np.pi / 3.0, np.pi, 6.0, 2.0 * np.pi):
        phi = np.full(N, c)
        rows.append((c, abs(eta_phase(phi)), nbar(phi, A, L)))
    ok_blind = all(abs(r[1] - 1.0) < 1e-13 for r in rows)
    ok_analytic = True
    for c, ep, nb in rows:
        ex = c * c * L / 2.0
        if abs(nb - ex) > 1e-10 * max(1.0, ex):
            ok_analytic = False

    phi0 = single_mode(L, N, 1, 2.0)
    d_eta = abs(abs(eta_phase(phi0 + 2.0 * np.pi)) - abs(eta_phase(phi0)))
    shift = nbar(phi0 + 2.0 * np.pi, A, L) - nbar(phi0, A, L)
    ok_shift = d_eta < 1e-13 and shift > 1e3
    return ok_blind, ok_analytic, ok_shift, rows, (d_eta, shift)


def D2():
    """单模解析对照。离散混叠修正为 J_{lN} 级，N=1280 下消失。"""
    L, N = 64.0, 1280
    rows = []
    worst = 0.0
    for a0 in (0.5, 1.0, 2.0, 3.0, 5.0):
        phi = single_mode(L, N, 1, a0)
        ep = abs(eta_phase(phi))
        ex = abs(jv(0, a0))
        worst = max(worst, abs(ep - ex))
        rows.append((a0, ep, ex, abs(ep - ex)))
    return worst < 1e-10, rows, worst


def D3():
    """非单调结构。eta_ph 的实部在 2.4048 与 5.5201 过零（J0 的两零点），
    在 3.8317 取极小 -0.40276；<N> 则严格单调。归零与相位翻转是份额类
    读数在结构上无法复现的形态。"""
    L, N = 64.0, 1280
    a0 = np.arange(0.0, 6.0001, 0.005)
    ph = np.array([np.mean(np.exp(1j * single_mode(L, N, 1, s))).real for s in a0])
    nb = np.array([nbar(single_mode(L, N, 1, s), A, L) for s in a0])
    z1, z2, xmin, vmin = 2.404825557695773, 5.520078110286311, 3.8317059, -0.4027594

    roots = []
    for i in range(len(ph) - 1):
        if ph[i] * ph[i + 1] < 0.0:
            t = ph[i] / (ph[i] - ph[i + 1])
            roots.append(a0[i] + t * (a0[i + 1] - a0[i]))
    ok_root = (len(roots) == 2 and abs(roots[0] - z1) < 0.01
               and abs(roots[1] - z2) < 0.02)
    imin = int(np.argmin(ph))
    ok_flip = abs(a0[imin] - xmin) < 0.01 and abs(ph[imin] - vmin) < 0.01
    ok_mono = bool((np.diff(nb) > 0.0).all())
    return ok_root, ok_flip, ok_mono, (roots, a0[imin], ph[imin], a0, ph, nb)


def D4():
    """模式分配依赖：总振幅固定、分到 M 个模式。总粒子数几乎不变，
    eta_ph 随 M 单调增（每个模式振幅变小、相消变弱）。份额类读数只依赖
    总量，结构上无法复现这种分配依赖。"""
    L, N = 64.0, 1280
    a0 = 3.0
    rows = []
    for M in (1, 2, 4):
        phi = np.zeros(N)
        for m in range(1, M + 1):
            phi += single_mode(L, N, m, a0 / np.sqrt(M))
        rows.append((M, abs(eta_phase(phi)), nbar(phi, A, L)))
    nbs = np.array([r[2] for r in rows])
    eps4 = np.array([r[1] for r in rows])
    spread_n = (nbs.max() - nbs.min()) / nbs.mean()
    spread_ep = eps4.max() - eps4.min()
    ok_mono = bool((np.diff(eps4) > 0.0).all())
    return spread_n < 0.10, ok_mono, spread_ep > 0.15, rows, spread_n, spread_ep


def D5():
    """拓扑背景分裂：kink 上 eta_ph = 1 - 4/L 收敛，<N> 线性发散。"""
    rows = []
    for L in (32.0, 64.0, 128.0):
        N = int(round(L / A))
        phi = kink(L, N)
        ep = abs(eta_phase(phi))
        nb = nbar(phi, A, L)
        rows.append((L, ep, (1.0 - ep) * L, nb, nb / L))
    ok_eta = all(abs(r[2] - 4.0) < 1e-3 for r in rows)
    nb = [r[3] for r in rows]
    ratio = (nb[2] - nb[1]) / (nb[1] - nb[0])
    ok_lin = abs(ratio - 2.0) < 0.05
    return ok_eta, ok_lin, ratio, rows


def D6():
    """基准归零后的剩余标度。kink 的空间平均相位是 pi，<N> 因此带上
    pi^2 L/2 的直流项（D1b 的实例）。把 kink 减去空间平均后再看 <N>：
    若仍线性发散，说明重设零点只能去掉直流项，kink 算符化还需拓扑投影。"""
    rows = []
    for L in (32.0, 64.0, 128.0):
        N = int(round(L / A))
        phi = kink(L, N)
        phic = phi - np.mean(phi)
        nb = nbar(phic, A, L)
        rows.append((L, nb, nb / L))
    nb = [r[1] for r in rows]
    ratio = (nb[2] - nb[1]) / (nb[1] - nb[0])
    ok_still_linear = abs(ratio - 2.0) < 0.20
    return ok_still_linear, ratio, rows


def make_figure(d3, rows5, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.special import jv as J0

    a0, ph, nb = d3[3], d3[4], d3[5]
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 3.6))
    ax[0].plot(a0, ph, lw=1.4, label="eta_ph = Re<exp(i phi)>")
    ax[0].plot(a0, J0(0, a0), "k--", lw=0.9, label="J0(phi0)")
    ax[0].axhline(0.0, color="0.7", lw=0.6)
    ax[0].set_xlabel("phi0")
    ax[0].set_ylabel("phase coherence")
    ax[0].legend(fontsize=7)
    axb = ax[0].twinx()
    axb.plot(a0, nb, color="C1", lw=1.2, label="<N>")
    axb.set_ylabel("<N>", color="C1")
    axb.legend(fontsize=7, loc="lower right")

    Ls = [r[0] for r in rows5]
    ax[1].plot(Ls, [r[2] for r in rows5], "o-", label="(1-eta_ph) L")
    ax[1].plot(Ls, [r[4] for r in rows5], "s-", label="<N>/L")
    ax[1].axhline(4.0, color="0.6", ls="--", lw=0.8)
    ax[1].set_xlabel("L")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ok1a, ok1b, ok1c, rows1, ctrl = D1()
    ok2, rows2, worst2 = D2()
    ok3a, ok3b, ok3c, d3 = D3()
    ok4a, ok4b, ok4c, rows4, spread_n, spread_ep = D4()
    ok5a, ok5b, ratio5, rows5 = D5()
    ok6, ratio6, rows6 = D6()

    print("D1 常数相位盲性（eta_ph=1）：", "PASS" if ok1a else "FAIL")
    print("D1 份额读数解析式 <N>=c^2 L/2：", "PASS" if ok1b else "FAIL")
    print("D1 拓扑平移 phi->phi+2pi：eta_ph 不变 %.2e，<N> 增量 %.2f"
          "（解析 2 pi^2 L = %.2f）："
          % (ctrl[0], ctrl[1], 2.0 * np.pi ** 2 * 64.0),
          "PASS" if ok1c else "FAIL")
    for c, ep, nb in rows1:
        print("    c=%.4f  eta_ph=%.15f  <N>=%.6f  解析 %.6f"
              % (c, ep, nb, c * c * 64.0 / 2.0))
    print("D2 单模解析对照：", "PASS" if ok2 else "FAIL",
          "| 最大偏差 %.3e" % worst2)
    for a0, ep, ex, dev in rows2:
        print("    phi0=%.1f  %.12f  J0=%.12f  dev=%.2e" % (a0, ep, ex, dev))
    print("D3 过零点：", "PASS" if ok3a else "FAIL",
          "| 实测 %.4f / %.4f（解析 %.4f / %.4f）"
          % (d3[0][0], d3[0][1], 2.4048, 5.5201))
    print("D3 相位翻转：", "PASS" if ok3b else "FAIL",
          "| 极小在 %.4f 取 %.4f（解析 3.8317 / -0.4028）" % (d3[1], d3[2]))
    print("D3 <N> 严格单调：", "PASS" if ok3c else "FAIL")
    print("D4 模式分配：<N> 相对展宽 %.4f（<0.10 %s）| eta_ph 随 M 严格单调增 %s"
          " | eta_ph 极差 %.4f（>0.15 %s）"
          % (spread_n, "PASS" if ok4a else "FAIL",
             "PASS" if ok4b else "FAIL", spread_ep, "PASS" if ok4c else "FAIL"))
    for M, ep, nb in rows4:
        print("    M=%d  eta_ph=%.6f  <N>=%.4f" % (M, ep, nb))
    print("D5 拓扑背景：eta_ph=1-4/L ", "PASS" if ok5a else "FAIL",
          "| <N> 差分比 %.4f（2.00 附近）" % ratio5,
          "PASS" if ok5b else "FAIL")
    for L, ep, val, nb, nbL in rows5:
        print("    L=%.0f  eta_ph=%.8f  (1-eta)L=%.6f  <N>=%.4f  <N>/L=%.4f"
              % (L, ep, val, nb, nbL))

    ok = (ok1a and ok1b and ok1c and ok2 and ok3a and ok3b and ok3c
          and ok4a and ok4b and ok4c and ok5a and ok5b and ok6)
    print("D6 基准归零后仍线性（差分比 %.4f，2.00 附近）：" % ratio6,
          "PASS" if ok6 else "FAIL")
    for L, nb, nbL in rows6:
        print("    L=%.0f  <N>'=%.4f  <N>'/L=%.4f" % (L, nb, nbL))

    make_figure(d3, rows5, "images/p882_eta_readout.png")
    print("图 -> images/p882_eta_readout.png")
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
