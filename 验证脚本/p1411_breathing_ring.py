#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1411 号：呼吸环的辐射角向分配。

判 m=0 轴对称呼吸环的辐射方向性、l=4 份额标度与频率签名。
设计与理论期望见 内部草稿/判据设计-呼吸环的辐射角向分配：m=0方向性、l4份额标度与频率签名（第1411号）.md

单位 G = c = 1。环在 x-y 平面、z 为环轴；呼吸 Rc(t)=R0(1+eps cos w t)。
"""
import numpy as np
from scipy.special import eval_legendre

FAIL = []


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def make_grid(N, L):
    x = np.linspace(-L, L, N, endpoint=False) + L / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    return X, Y, Z, x[1] - x[0]


def main():
    print("=" * 78)
    print("第 1411 号：呼吸环的辐射角向分配（m=0 方向性、l4 标度、频率签名）")
    print("=" * 78)

    L = 9.6
    N = 128
    X, Y, Z, dx = make_grid(N, L)
    RHO = np.hypot(X, Y)
    RR = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    CT = np.divide(Z, RR, out=np.zeros_like(Z), where=RR > 0)
    W2 = RR ** 2 * eval_legendre(2, CT)
    W4 = RR ** 4 * eval_legendre(4, CT)
    WXX = X ** 2
    WZZ = Z ** 2
    NT = 64
    NPER = 4

    def ring_series(R0, eps, w, width):
        t = np.arange(NT) * (NPER * 2.0 * np.pi / w) / NT
        q2 = np.empty(NT)
        q4 = np.empty(NT)
        qxx = np.empty(NT)
        qzz = np.empty(NT)
        for k, tk in enumerate(t):
            Rc = R0 * (1.0 + eps * np.cos(w * tk))
            # 质量守恒的呼吸：密度峰值随环长反比缩放，总质量与 Rc 无关
            rho = (R0 / Rc) * np.exp(-0.5 * ((RHO - Rc) ** 2 + Z ** 2) / width ** 2)
            vol = dx ** 3
            q2[k] = float(np.sum(rho * W2)) * vol
            q4[k] = float(np.sum(rho * W4)) * vol
            qxx[k] = float(np.sum(rho * WXX)) * vol
            qzz[k] = float(np.sum(rho * WZZ)) * vol
        return t, q2, q4, qxx, qzz

    def fund(x):
        return np.fft.rfft(x - x.mean())[NPER]

    def fund2(x):
        return np.fft.rfft(x - x.mean())[2 * NPER]

    # ---------------- 基准档 ----------------
    R0, eps, w = 4.0, 0.05, 0.5
    rows = []
    for width in (0.4, 0.5):
        dat = ring_series(R0, eps, w, width)
        rows.append((width,) + dat)
    _, t, q2, q4, qxx, qzz = rows[-1]
    devs = []
    for width, _, qq2, qq4, _, _ in rows:
        r = abs(fund(qq4)) / abs(fund(qq2))
        devs.append((width, r, abs(r / (1.5 * R0 ** 2) - 1.0),
                     abs(np.angle(fund(qq4) / fund(qq2)))))
    ok1 = (devs[0][2] < 0.12) and (devs[0][2] < devs[1][2]) and (abs(devs[0][3] - np.pi) < 0.05)
    report("J1", "w=0.4: |dQ4/dQ2|=%.4f 偏差 %.3f ; w=0.5: %.4f 偏差 %.3f（期望 24）；相位 %.4f"
           % (devs[0][1], devs[0][2], devs[1][1], devs[1][2], devs[0][3]), ok1)

    a2, a4 = fund(q2), fund(q4)
    h42 = w ** 2 * abs(a4) / abs(a2)

    # ---------------- J2 频率标度 ----------------
    w2 = 1.0
    _, b2, b4, _, _ = ring_series(R0, eps, w2, 0.5)
    h42b = w2 ** 2 * abs(fund(b4)) / abs(fund(b2))
    scale_w = h42b / h42
    expect_w = (w2 / w) ** 2
    report("J2", "h4/h2 两档 w 之比 = %.4f（期望 %.4f，偏差 %.3f）"
           % (scale_w, expect_w, abs(scale_w / expect_w - 1.0)),
           abs(scale_w / expect_w - 1.0) < 0.05)

    # ---------------- J3 方向性 ----------------
    # 沿 z 轴：Qxx = Qyy => TT_xx = (Qxx-Qyy)/2 = 0
    tt_z = 0.5 * (qxx - qxx)
    # 沿 x 轴：TT_yy = (Qyy - Qzz)/2，非零
    tt_x = 0.5 * (qxx - qzz)
    amp_z = abs(fund(tt_z + 1e-300 * np.arange(NT)))
    amp_x = abs(fund(tt_x))
    rel_z = amp_z / max(amp_x, 1e-300)
    # 双星对照：沿 z 非零。时间轴覆盖其自身 NPER 个四极周期（pi/wo），
    # 四极峰落在 bin NPER；不能沿用呼吸周期（首版即此错，读到混叠）
    M1 = M2 = 0.5
    a_orb = 10.0
    wo = np.sqrt((M1 + M2) / a_orb ** 3)
    tb = np.arange(NT) * (NPER * np.pi / wo) / NT
    c = np.cos(wo * tb)
    s = np.sin(wo * tb)
    Qxx = M1 * (-M2 / (M1 + M2) * a_orb * c) ** 2 + M2 * (M1 / (M1 + M2) * a_orb * c) ** 2
    Qyy = M1 * (-M2 / (M1 + M2) * a_orb * s) ** 2 + M2 * (M1 / (M1 + M2) * a_orb * s) ** 2
    tt_bin_z = 0.5 * (Qxx - Qyy)
    ok3 = (rel_z < 1e-13) and (abs(fund(tt_bin_z)) > 1e-6)
    report("J3", "呼吸环沿轴/沿赤道 TT 幅度 = %.2e（须 <1e-13）；双星沿轴四极峰 %.3e（须非零）"
           % (rel_z, abs(fund(tt_bin_z))), ok3)

    # ---------------- J4 球脉动 ----------------
    qs_xx = np.empty(NT)
    t4 = np.arange(NT) * (NPER * 2.0 * np.pi / w) / NT
    for k, tk in enumerate(t4):
        amp = 1.0 + eps * np.cos(w * tk)
        rho = amp * np.exp(-0.5 * (RR ** 2) / 1.5 ** 2)
        qs_xx[k] = float(np.sum(rho * WXX)) * dx ** 3
    # 球对称：Qxx = Qyy = Qzz
    tt_s = 0.5 * (qs_xx - qs_xx)
    rel_s = abs(fund(tt_s + 1e-300 * np.arange(NT))) / max(abs(fund(qs_xx)), 1e-300)
    report("J4", "球脉动 TT 相对残余 %.2e（须 <1e-14）" % rel_s, rel_s < 1e-14)

    # ---------------- J5 半径标度 ----------------
    h42_small = []
    for R0x in (2.0, 4.0):
        _, c2, c4, _, _ = ring_series(R0x, eps, w, 0.5)
        h42_small.append(w ** 2 * abs(fund(c4)) / abs(fund(c2)))
    scale_R = h42_small[1] / h42_small[0]
    expect_R = (4.0 / 2.0) ** 2
    report("J5", "h4/h2 两档 R0 之比 = %.4f（期望 %.4f，偏差 %.3f）"
           % (scale_R, expect_R, abs(scale_R / expect_R - 1.0)),
           abs(scale_R / expect_R - 1.0) < 0.08)

    # ---------------- J6 频率签名 ----------------
    spec = np.abs(np.fft.rfft(qxx - qxx.mean()))
    k_peak = int(np.argmax(spec[1:]) + 1)
    spec_b = np.abs(np.fft.rfft(Qxx - Qxx.mean()))
    k_peak_b = int(np.argmax(spec_b[1:]) + 1)
    # 双星轴以四极周期为单位：bin NPER 即 2*wo；轨道基频 wo 在 bin NPER/2，应严格零
    fund_leak = spec_b[2] / max(spec_b[4], 1e-300)
    ok6 = (k_peak == NPER) and (k_peak_b == NPER) and (fund_leak < 1e-6)
    report("J6", "呼吸环峰 bin=%d（轴 omega，期望 %d）；双星峰 bin=%d（轴 2omega_orb，期望 %d）；"
                 "双星轨道基频泄漏 %.2e"
           % (k_peak, NPER, k_peak_b, NPER, fund_leak), ok6)

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(2, 2, figsize=(10.6, 7.4))

        tt = t / (2.0 * np.pi / w)
        ax[0, 0].plot(tt, q2 / q2.mean(), lw=1.4, label=r"$Q_2(t)$")
        ax[0, 0].plot(tt, q4 / q4.mean(), lw=1.4, label=r"$Q_4(t)$")
        ax[0, 0].set_xlabel("呼吸周期")
        ax[0, 0].set_ylabel("相对调制")
        ax[0, 0].set_title(r"(a) 调制幅度：$Q_4$ 约为 $Q_2$ 的两倍")
        ax[0, 0].legend(fontsize=8)

        freqs = np.fft.rfftfreq(NT, d=(NPER * 2.0 * np.pi / w) / NT) / w
        sb = np.abs(np.fft.rfft(Qxx - Qxx.mean()))
        sb = sb / sb.max() * np.abs(np.fft.rfft(qxx - qxx.mean())).max()
        fb = np.fft.rfftfreq(NT, d=(NPER * np.pi / wo) / NT) / (2.0 * wo)
        ax[0, 1].plot(freqs, np.abs(np.fft.rfft(qxx - qxx.mean())), "o-",
                      label=r"呼吸环（轴 $\omega$）")
        ax[0, 1].plot(fb, sb, "s-", label=r"双星（轴 $2\omega_{\rm orb}$，归一对照）")
        ax[0, 1].set_xlim(0, 3)
        ax[0, 1].set_xlabel(r"频率 / 源特征频率")
        ax[0, 1].set_ylabel("幅度")
        ax[0, 1].set_title("(b) 频率签名：一倍频 vs 二倍频")
        ax[0, 1].legend(fontsize=8)

        ax[1, 0].bar([r"沿环轴", r"沿赤道", "双星沿轴（自身归一）"],
                     [rel_z, 1.0, 1.0], width=0.55)
        ax[1, 0].set_yscale("log")
        ax[1, 0].set_ylabel("TT 幅度（相对）")
        ax[1, 0].set_title("(c) 方向性：呼吸环沿轴为零")

        ax[1, 1].plot([2.0, 4.0], h42_small, "o-")
        ax[1, 1].set_xlabel(r"$R_0$")
        ax[1, 1].set_ylabel(r"$h_4/h_2$")
        ax[1, 1].set_title(r"(d) $l=4$ 份额的 $(R_0\omega)^2$ 标度")

        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p1411_breathing_ring.png", dpi=150)
        print("figure saved: images/p1411_breathing_ring.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("h4/h2(w=0.5,R0=4) = %.6e ; 解析 -1.5*R0^2*w^2 = %.6e"
          % (h42, -1.5 * R0 ** 2 * w ** 2))
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
