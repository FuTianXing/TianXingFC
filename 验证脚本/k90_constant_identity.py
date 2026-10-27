# -*- coding: utf-8 -*-
"""k_90/eta ≈ pi 的常数身份解析定案：分位数由解析谱密度直接积分（第942号）

背景：第 918 号实测 kink 占据谱特征动量 k_90/eta 三档 3.142/3.043/3.093
（eta = 0.5/1.0/2.0，相对展宽 3.2%），读作「pi 量级、与极点链干涉半周期
同源」。第 929 号给出解析式（第 920 号口径的极点竖列修正后仍成立）：

    tilde psi_1(q) = -2 pi q [ 1/sinh(pi q/2) + 1/cosh(pi q/2) ]

宽度换标：kink(eta x) 的谱 tilde psi^eta_k = (1/eta) tilde psi_1(k/eta)。
连续谱密度 rho(k; eta) = omega_k |tilde psi^eta_k|^2，omega = sqrt(1+k^2)，
1/eta^2 常数在归一化累计中消去，换元 q = k/eta 后 eta 只进 omega 因子：

    F(K; eta) = int_{2}^{K/eta} sqrt(1+eta^2 q^2) |tilde psi_1(q)|^2 dq
              / int_{2}^{inf} 同一被积函数 dq

k_90 的 918 号口径：k > 2*eta 区间从 2*eta 起累计占据达 90% 的分位动量。
本号用解析谱密度直接积分求这个分位数，裁定三件事：

    一、k_90 是解析谱的固有形状量（连续值与 918 格点读数一致），不是格点伪影；
    二、k_90/eta ≈ pi 是身份还是巧合级近似（偏差如实定案）；
    三、三档 3.2% 展宽的来源是否为 omega 扭曲（eta 只通过 sqrt(1+eta^2 q^2)
        进入累计函数，eta 越大扭曲越强）。

判据：
    A1a 连续-格点一致：K90_cont(eta=1) 与格点复算值（918 同口径 L=64）差 < 2%
    A1b 格点复现：格点 K90/eta 三档对 918 注记读数（3.142/3.043/3.093）差 < 0.5%
    A2  pi 级近似：|K90_cont(eta=1) - pi|/pi < 0.05（918 实测展宽量级的预算；
        FAIL 则「pi 表述」降级为巧合级并登记精确值）
    A3  omega 扭曲归因：三档理论 K90/eta 展宽 >0 且方向 eta 大者大（eta 只进
        omega 因子的直接推论）；omega=1 对照展宽精确为零
    A3b 吸附伪影定案：格点 K90 与连续值之差不超过一格 Delta k（分位数被网格
        吸附，O(Delta k) 锯齿）；eta=0.5 档格点读数 1.5708 精确等于网格点
        k_16 = 16*(2 pi/64) = pi/2——918 读数 3.142 与 pi 的表面重合由吸附解释
    A4  区间口径敏感性：全谱（含 k < 2eta）90% 分位与极点支分位相对差 > 10%，
        且极点支 K90 > 2*eta（分位落在区间内），三档成立

运行：python 验证脚本/k90_constant_identity.py
"""
import numpy as np

A = 0.05
ETAS = (0.5, 1.0, 2.0)
L = 64.0
K90_918 = {0.5: 3.142, 1.0: 3.043, 2.0: 3.093}


def tilde1(q):
    """宽度 1 的解析谱系数（929 号口径）。"""
    return -2.0 * np.pi * q * (1.0 / np.sinh(np.pi * q / 2.0)
                               + 1.0 / np.cosh(np.pi * q / 2.0))


def cum_fraction(K, eta, omega_mode="full"):
    """F(K; eta)：k > 2*eta 区间从 2*eta 起累计占据份额（连续解析积分）。"""
    q = np.linspace(2.0, 80.0, 400001)
    rho = np.abs(tilde1(q)) ** 2
    if omega_mode == "full":
        rho = rho * np.sqrt(1.0 + (eta * q) ** 2)
    F = np.concatenate([[0.0], np.cumsum(0.5 * (rho[1:] + rho[:-1])
                                         * np.diff(q))])
    kaxis = eta * q
    total = F[-1]
    cum = F / total
    idx = np.searchsorted(cum, 0.9)
    if idx <= 0 or idx >= len(cum):
        return np.nan, kaxis, cum
    c0, c1 = cum[idx - 1], cum[idx]
    k0, k1 = kaxis[idx - 1], kaxis[idx]
    return k0 + (0.9 - c0) / (c1 - c0) * (k1 - k0), kaxis, cum


def k90_cont(eta, omega_mode="full"):
    val, _, _ = cum_fraction(0.0, eta, omega_mode)
    return val


def k90_grid(eta, L=L, a=A):
    """格点侧复算（918 号同口径）。"""
    N = int(round(L / a))
    x = (np.arange(N) - (N - 1) / 2.0) * a
    phi = 4.0 * np.arctan(np.exp(eta * x))
    psi = np.exp(1j * phi) - 1.0
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=a)
    om = np.sqrt(1.0 + (2.0 * np.sin(k * a / 2.0) / a) ** 2)
    n = om * np.abs(a * np.fft.fft(psi)) ** 2 / (2.0 * L)
    mask = k > 2.0 * eta
    kp, np_ = k[mask], n[mask]
    o = np.argsort(kp)
    kp, np_ = kp[o], np_[o]
    cum = np.cumsum(np_) / np_.sum()
    return kp[np.searchsorted(cum, 0.9)]


def k90_full_spectrum(eta, L=L, a=A):
    """全谱口径（含 k < 2eta）的 90% 分位——A4 恒真对照用。"""
    N = int(round(L / a))
    x = (np.arange(N) - (N - 1) / 2.0) * a
    phi = 4.0 * np.arctan(np.exp(eta * x))
    psi = np.exp(1j * phi) - 1.0
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=a)
    om = np.sqrt(1.0 + (2.0 * np.sin(k * a / 2.0) / a) ** 2)
    n = om * np.abs(a * np.fft.fft(psi)) ** 2 / (2.0 * L)
    mask = k > 0
    kp, np_ = k[mask], n[mask]
    o = np.argsort(kp)
    kp, np_ = kp[o], np_[o]
    cum = np.cumsum(np_) / np_.sum()
    return kp[np.searchsorted(cum, 0.9)]


def make_figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 4.0))
    q = np.linspace(2.0, 12.0, 4001)
    rho1 = np.abs(tilde1(q)) ** 2
    for eta in ETAS:
        rho = rho1 * np.sqrt(1.0 + (eta * q) ** 2)
        c = np.concatenate([[0.0], np.cumsum(0.5 * (rho[1:] + rho[:-1])
                                             * np.diff(q))])
        c = c / c[-1]
        ax[0].plot(eta * q, c, label="eta=%.1f" % eta)
    ax[0].axhline(0.9, color="0.5", ls="--", lw=0.8)
    ax[0].axvline(np.pi, color="tab:red", ls=":", lw=1.0, label="pi")
    ax[0].set_xlabel("K")
    ax[0].set_ylabel("F(K)  (cumulative from 2*eta)")
    ax[0].set_xlim(2.0, 8.0)
    ax[0].set_ylim(0, 1.02)
    ax[0].legend(fontsize=8)
    ax[0].set_title("(a) continuum cumulative F(K)")
    # eta=0.5: 格点阶梯吸附到 k_16 = pi/2
    eta = 0.5
    N = int(round(L / A))
    x = (np.arange(N) - (N - 1) / 2.0) * A
    psi = np.exp(1j * 4.0 * np.arctan(np.exp(eta * x))) - 1.0
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=A)
    om = np.sqrt(1.0 + (2.0 * np.sin(k * A / 2.0) / A) ** 2)
    n = om * np.abs(A * np.fft.fft(psi)) ** 2 / (2.0 * L)
    m = k > 2.0 * eta
    kp, np_ = k[m], n[m]
    o = np.argsort(kp)
    kp, np_ = kp[o], np_[o]
    cg = np.cumsum(np_) / np_.sum()
    qc = np.linspace(2.0, 4.0, 2000)
    rc = np.abs(tilde1(qc)) ** 2 * np.sqrt(1.0 + (eta * qc) ** 2)
    cc = np.concatenate([[0.0], np.cumsum(0.5 * (rc[1:] + rc[:-1])
                                          * np.diff(qc))])
    cc = cc / cc[-1]
    ax[1].plot(kp, cg, ".", ms=3, label="grid (L=64)")
    ax[1].plot(eta * qc, cc, "-", color="0.6", label="continuum")
    ax[1].axvline(np.pi / 2, color="tab:red", ls=":", lw=1.0,
                  label="k_16 = pi/2 (grid point)")
    ax[1].axhline(0.9, color="0.5", ls="--", lw=0.8)
    ax[1].set_xlabel("k")
    ax[1].set_ylabel("F(k)")
    ax[1].set_xlim(1.0, 2.6)
    ax[1].legend(fontsize=8)
    ax[1].set_title("(b) eta=0.5: lattice snapping to pi/2")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    pi = np.pi

    # A1a/A1b：连续 vs 格点，格点归一值 vs 918 注记
    k90c = {eta: k90_cont(eta) for eta in ETAS}
    k90g = {eta: k90_grid(eta) for eta in ETAS}
    d_cont_grid = abs(k90c[1.0] - k90g[1.0]) / k90g[1.0]
    ok1a = d_cont_grid < 0.02
    d_918 = max(abs(k90g[e] / e - K90_918[e]) / K90_918[e] for e in ETAS)
    ok1b = d_918 < 0.005
    print("A1a 连续-格点一致：", "PASS" if ok1a else "FAIL",
          "| K90_cont(1)=%.6f  格点=%.6f  差 %.4f%%"
          % (k90c[1.0], k90g[1.0], 100 * d_cont_grid))
    print("A1b 格点复现 918（K90/eta）：", "PASS" if ok1b else "FAIL",
          "| 三档最大差 %.4f%%" % (100 * d_918))
    for eta in ETAS:
        print("    eta=%.1f  K90 连续 %.4f  格点 %.4f  归一格点 %.4f  918注记 %.3f"
              % (eta, k90c[eta], k90g[eta], k90g[eta] / eta, K90_918[eta]))

    # A2：pi 级近似裁定
    dev_pi = abs(k90c[1.0] - pi) / pi
    ok2 = dev_pi < 0.05
    print("A2 pi 级近似：", "PASS" if ok2 else "FAIL",
          "| K90_cont(1)=%.6f  对 pi 偏差 %.4f%%" % (k90c[1.0], 100 * dev_pi))

    # A3：omega 扭曲归因（理论侧）
    r_cont = np.array([k90c[e] / e for e in ETAS])
    spread_full = (r_cont.max() - r_cont.min()) / r_cont.mean()
    r_flat = np.array([k90_cont(e, omega_mode="flat") / e for e in ETAS])
    spread_flat = (r_flat.max() - r_flat.min()) / r_flat.mean()
    ok_dir = r_cont[2] > r_cont[0]
    ok3 = ok_dir and spread_full > 0.001 and spread_flat < 1e-12
    print("A3 omega 扭曲归因：", "PASS" if ok3 else "FAIL",
          "| 方向(eta大者大) %s" % ok_dir)
    print("    理论 K90/eta 三档: %s（展宽 %.4f%%）"
          % (", ".join("%.4f" % v for v in r_cont), 100 * spread_full))
    print("    omega=1 对照三档: %s（展宽 %.2e%%）"
          % (", ".join("%.4f" % v for v in r_flat), 100 * spread_flat))

    # A3b：吸附伪影定案
    dk = 2.0 * pi / L
    ok3b = True
    for eta in ETAS:
        dev = abs(k90g[eta] - k90c[eta])
        good = dev <= dk
        ok3b &= good
        print("    eta=%.1f  |格点-连续| = %.4f  <= Delta k = %.4f  %s"
              % (eta, dev, dk, "OK" if good else "FAIL"))
    k16 = 16.0 * dk
    snap = abs(k90g[0.5] - k16) < 1e-9 and abs(k16 - pi / 2) < 1e-9
    print("    eta=0.5 格点读数 %.4f 对网格点 k_16=%.4f=pi/2 的吸附 %s"
          % (k90g[0.5], k16, "成立" if snap else "不成立"))
    ok3b &= snap
    print("A3b 吸附伪影定案：", "PASS" if ok3b else "FAIL")

    # A4：区间口径敏感性
    ok4 = True
    for eta in ETAS:
        kf = k90_full_spectrum(eta)
        ke = k90g[eta]
        good = abs(kf - ke) / ke > 0.10 and ke > 2.0 * eta
        ok4 &= good
        print("    eta=%.1f  全谱分位 %.3f  极点支 %.3f  相对差 %.1f%%  %s"
              % (eta, kf, ke, 100 * abs(kf - ke) / ke, "OK" if good else "FAIL"))
    print("A4 区间口径敏感性：", "PASS" if ok4 else "FAIL")

    ok = ok1a and ok1b and ok2 and ok3 and ok3b and ok4
    make_figure("images/p942_k90_identity.png")
    print("图 -> images/p942_k90_identity.png")
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
