# -*- coding: utf-8 -*-
"""能量权重与粒子数权重：场类型决定平均类型（拓扑荷投影的能量恒等式）

背景：第 888 号把 kink 的模式展开基底换成紧致化变量 psi = exp(i phi) - 1，得到与场长
无关的投影粒子数 5.4298，并记下「与 863 号的加权调和平均口径一致」这一接口。本轮
核查该接口，发现两件事。

其一，投影有能量恒等式。连续极限下 omega_k^2 = 1 + k^2，故
    H0(psi) = (1/2L) sum omega^2 |tilde psi|^2
            = (1/2) int (|psi|^2 + |psi'|^2) dx
            = int (1 - cos phi) dx + (1/2) int phi'^2 dx = E_SG(phi),
因为 |psi|^2 = 2(1 - cos phi)、|psi'|^2 = phi'^2。所以紧致化变量的自由场能量恰好
等于原场的非线性能量。kink 的 H0 = M_K = 8。

其二，平均类型由场类型决定。863 号给的 M/<N> = 1/<omega^{-1}>（以 |v|^2 为权的调和
平均）只对速度场成立；静态位移场的 H0/<N> 是以 omega|psi|^2 为权的算术平均。两者
一般不等，kink 上差 8.5%。

判据：
    E1 能量恒等式 H0(psi) = E_SG(phi)，kink 与 sech 与 breather 三构型
    E2 速度场侧复现 863：平均类型为调和
    E3 位移场侧平均类型为算术（代数恒等）
    E4 算术与调和的分离度，随谱宽单调增
    E5 窄谱极限下分离度趋于零
模型口径沿用第 863 号：omega_k = sqrt(1 + (2 sin(k a / 2) / a)^2)，质量 1。
运行：python 验证脚本/energy_weight_average_type.py
"""
import numpy as np

A = 0.05
L = 64.0


def make_grid(L, a):
    N = int(round(L / a))
    x = (np.arange(N) - (N - 1) / 2.0) * a
    return x, N


def omega_of(N, a, L):
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=a)
    return np.sqrt(1.0 + (2.0 * np.sin(k * a / 2.0) / a) ** 2), k


def read_phi(phi, a, L):
    """静态位移场：H0 = sum omega^2 |ph|^2 /(2L)，<N> = sum omega |ph|^2 /(2L)。"""
    N = len(phi)
    om, k = omega_of(N, a, L)
    f2 = np.abs(a * np.fft.fft(phi)) ** 2
    return (om ** 2 * f2).sum() / (2.0 * L), (om * f2).sum() / (2.0 * L), om, f2


def read_v(v, a, L):
    """速度场（863 口径）：H0 = sum |v|^2 /(2L)，<N> = sum |v|^2/omega /(2L)。"""
    N = len(v)
    om, k = omega_of(N, a, L)
    f2 = np.abs(a * np.fft.fft(v)) ** 2
    return f2.sum() / (2.0 * L), (f2 / om).sum() / (2.0 * L), om, f2


def energy_sg(phi, a):
    """sine-Gordon 静态能量，非周期求积（846 与 870 号的教训）。"""
    grad = np.zeros_like(phi)
    grad[:-1] = (phi[1:] - phi[:-1]) / a
    return (0.5 * grad ** 2 + (1.0 - np.cos(phi))).sum() * a


def kink(L, N):
    x, _ = make_grid(L, A)
    return 4.0 * np.arctan(np.exp(x))


def sech_pulse(L, N, width):
    x, _ = make_grid(L, A)
    return 1.0 / np.cosh(x / width)


def breather(L, N, eta):
    x, _ = make_grid(L, A)
    om = np.sqrt(1.0 - eta ** 2)
    return 4.0 * np.arctan(eta / (om * np.cosh(eta * x)))


def E1():
    """能量恒等式 H0(psi) = E_SG(phi)。"""
    rows = []
    x, N = make_grid(L, A)
    cases = [("kink", kink(L, N)),
             ("sech w=1", sech_pulse(L, N, 1.0)),
             ("breather 0.3", breather(L, N, 0.3)),
             ("breather 0.5", breather(L, N, 0.5)),
             ("breather 0.8", breather(L, N, 0.8))]
    for name, ph in cases:
        psi = np.exp(1j * ph) - 1.0
        h0, nb, om, f2 = read_phi(psi, A, L)
        es = energy_sg(ph, A)
        rows.append((name, h0, es, abs(h0 - es) / es))
    ok = all(r[3] < 1e-3 for r in rows)
    return ok, rows


def E2():
    """速度场侧：平均类型为以 |v|^2 为权的调和平均（863 复现）。"""
    rows = []
    for eta in (0.2, 0.5, 0.8):
        x, N = make_grid(L, A)
        v = 4.0 * eta / np.cosh(eta * x)
        h0, nb, om, f2 = read_v(v, A, L)
        meas = h0 / nb
        harm = f2.sum() / (f2 / om).sum()
        arith = (om * f2).sum() / f2.sum()
        rows.append((eta, meas, harm, arith, abs(meas - harm) / harm))
    ok = all(r[4] < 1e-12 for r in rows)
    return ok, rows


def E3():
    """位移场侧：平均类型为以 omega|psi|^2 为权的算术平均。"""
    rows = []
    x, N = make_grid(L, A)
    for name, ph in [("kink", kink(L, N)), ("sech w=1", sech_pulse(L, N, 1.0))]:
        psi = np.exp(1j * ph) - 1.0
        h0, nb, om, f2 = read_phi(psi, A, L)
        meas = h0 / nb
        g = om * f2
        arith = (om * g).sum() / g.sum()
        harm = g.sum() / (g / om).sum()
        rows.append((name, meas, arith, harm, abs(meas - arith) / arith, arith / harm))
    ok = all(r[4] < 1e-12 and r[5] > 1.001 for r in rows)
    return ok, rows


def E4():
    """算术与调和的分离度随谱宽（窄脉冲）单调增。"""
    rows = []
    x, N = make_grid(L, A)
    for w in (4.0, 2.0, 1.0, 0.5):
        ph = sech_pulse(L, N, w)
        psi = np.exp(1j * ph) - 1.0
        h0, nb, om, f2 = read_phi(psi, A, L)
        g = om * f2
        arith = (om * g).sum() / g.sum()
        harm = g.sum() / (g / om).sum()
        rows.append((w, arith / harm))
    vals = np.array([r[1] for r in rows])
    ok = bool((np.diff(vals) > 0.0).all())
    return ok, rows


def E5():
    """宽脉冲（窄谱）极限下分离度趋于零。"""
    x, N = make_grid(L, A)
    ph = sech_pulse(L, N, 8.0)
    psi = np.exp(1j * ph) - 1.0
    h0, nb, om, f2 = read_phi(psi, A, L)
    g = om * f2
    ratio = ((om * g).sum() / g.sum()) / (g.sum() / (g / om).sum())
    return ratio - 1.0 < 1e-3, ratio


def make_figure(E4rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1, figsize=(5.2, 3.6))
    ws = [1.0 / r[0] for r in E4rows]
    rs = [r[1] for r in E4rows]
    ax.semilogx(ws, rs, "o-")
    ax.axhline(1.0, color="0.6", ls="--", lw=0.8)
    ax.set_xlabel("spectral width ~ 1/w")
    ax.set_ylabel("arithmetic / harmonic")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ok1, rows1 = E1()
    ok2, rows2 = E2()
    ok3, rows3 = E3()
    ok4, rows4 = E4()
    ok5, ratio5 = E5()

    print("E1 能量恒等式 H0(psi) = E_SG(phi)：", "PASS" if ok1 else "FAIL")
    for name, h0, es, dev in rows1:
        print("    %-14s H0=%.8f  E_SG=%.8f  相对差 %.2e" % (name, h0, es, dev))
    print("E2 速度场为调和平均（863 复现）：", "PASS" if ok2 else "FAIL")
    for eta, meas, harm, arith, dev in rows2:
        print("    eta=%.1f  H0/<N>=%.8f  调和=%.8f  算术=%.8f  偏差 %.2e"
              % (eta, meas, harm, arith, dev))
    print("E3 位移场为算术平均且与调和分离：", "PASS" if ok3 else "FAIL")
    for name, meas, arith, harm, dev, ratio in rows3:
        print("    %-10s H0/<N>=%.6f  算术=%.6f  调和=%.6f  偏差 %.2e  比 %.4f"
              % (name, meas, arith, harm, dev, ratio))
    print("E4 分离度随谱宽单调增：", "PASS" if ok4 else "FAIL")
    for w, ratio in rows4:
        print("    w=%.1f  算术/调和=%.6f" % (w, ratio))
    print("E5 窄谱极限分离度趋零：", "PASS" if ok5 else "FAIL",
          "| w=8 时比 = %.8f" % ratio5)

    ok = ok1 and ok2 and ok3 and ok4 and ok5
    make_figure(rows4, "images/p894_average_type.png")
    print("图 -> images/p894_average_type.png")
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
