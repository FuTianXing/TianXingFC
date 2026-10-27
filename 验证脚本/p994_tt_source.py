#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 994 号：辐射段 TT 源项。

从写事件给出的应力张量出发，判张量扇区的源是否内生成立。
设计与理论期望见 内部草稿/判据设计-辐射段TT源项：从写事件到四极辐射的构造链与三替身（第994号）.md

单位 G = c = 1。两体圆轨道，质心系，观察方向沿轨道法向。
FFT 谱微分要求时间轴覆盖整数个四极周期，本轮按此构造。
"""
import numpy as np

FAIL = []


def orbit(M1, M2, a, t):
    """两体圆轨道。返回 x1, x2, w（位置形状 (3,N)）。"""
    M = M1 + M2
    w = np.sqrt(M / a ** 3)
    c = np.cos(w * t)
    s = np.sin(w * t)
    x1 = np.stack([-M2 / M * a * c, -M2 / M * a * s, np.zeros_like(t)])
    x2 = np.stack([+M1 / M * a * c, +M1 / M * a * s, np.zeros_like(t)])
    return x1, x2, w


def time_axis(M1, M2, a, N=2048, n_quad=8):
    """覆盖 n_quad 个四极周期（四极周期 = pi/w）的时间轴。"""
    w = np.sqrt((M1 + M2) / a ** 3)
    T2 = np.pi / w
    return np.arange(N) * (n_quad * T2) / N, w, T2


def quadrupole(m1, x1, m2, x2):
    """I_ij = sum m x_i x_j，去迹 Q_ij = I_ij - (1/3) delta trI。"""
    N = x1.shape[1]
    I = np.zeros((3, 3, N))
    for i in range(3):
        for j in range(3):
            I[i, j] = m1 * x1[i] * x1[j] + m2 * x2[i] * x2[j]
    tr = I[0, 0] + I[1, 1] + I[2, 2]
    return I - (1.0 / 3.0) * tr[None, None, :] * np.eye(3)[:, :, None]


def tt_project(T, n):
    """横向无迹投影 Lambda_ij^kl T_kl。"""
    P = np.eye(3) - np.outer(n, n)
    TT = np.einsum('ik,klt,jl->ijt', P, T, P)
    trPQ = np.einsum('kl,klt->t', P, T)
    return TT - 0.5 * P[:, :, None] * trPQ[None, None, :]


def d3_fft(F, t):
    """对严格周期采样序列做三阶时间导数（FFT 谱微分）。"""
    n = F.shape[-1]
    dt = t[1] - t[0]
    freqs = 2.0 * np.pi * np.fft.fftfreq(n, d=dt)
    Fh = np.fft.fft(F, axis=-1)
    return np.real(np.fft.ifft((1j * freqs) ** 3 * Fh, axis=-1))


def report(tag, value, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, value))
    if not ok:
        FAIL.append(tag)


def main():
    print("=" * 78)
    print("第 994 号：辐射段 TT 源项（G=c=1，两体圆轨道）")
    print("=" * 78)

    M1, M2, a = 0.5, 0.5, 10.0
    M = M1 + M2
    mu = M1 * M2 / M
    t, w, T2 = time_axis(M1, M2, a)
    x1, x2, _ = orbit(M1, M2, a, t)
    Q = quadrupole(M1, x1, M2, x2)
    n = np.array([0.0, 0.0, 1.0])
    QTT = tt_project(Q, n)
    d3QTT = d3_fft(QTT, t)
    amp = np.max(np.abs(d3QTT))
    amp_ana = 4.0 * mu * a ** 2 * w ** 3

    # S1 TT 投影杀迹
    A = np.sin(w * t) + 0.7
    T_trace = np.zeros((3, 3, t.size))
    for i in range(3):
        T_trace[i, i] = A
    TT_tr = tt_project(T_trace, n)
    s1 = np.max(np.abs(TT_tr)) / np.max(np.abs(T_trace))
    report("S1", "max|TT(A*delta)|/max|A delta| = %.3e (expect 0)" % s1, s1 < 1e-15)

    # S2 匀速不辐射（三次差分对二次多项式严格零）、圆周辐射
    v0 = 0.2
    x1u = np.stack([v0 * t, np.zeros_like(t), np.zeros_like(t)])
    x2u = np.stack([v0 * t + 1.0, np.zeros_like(t), np.zeros_like(t)])
    Qu = tt_project(quadrupole(M1, x1u, M2, x2u), n)
    dt = t[1] - t[0]
    d3u = np.diff(Qu, n=3, axis=-1) / dt ** 3
    s2u = np.max(np.abs(d3u)) / max(np.max(np.abs(Qu)), 1e-300)
    ok2 = (s2u < 1e-10) and (amp > 1e-4)
    report("S2", "uniform d3(scaled)=%.3e  circular max|d3QTT|=%.6f" % (s2u, amp), ok2)

    # S3 双星振幅的 mu 依赖
    M1b, M2b = 0.8, 0.2
    mub = M1b * M2b / (M1b + M2b)
    x1b, x2b, _ = orbit(M1b, M2b, a, t)
    d3Qb = d3_fft(tt_project(quadrupole(M1b, x1b, M2b, x2b), n), t)
    ampb = np.max(np.abs(d3Qb))
    ratio = ampb / amp
    expect = mub / mu
    s3 = abs(ratio / expect - 1.0)
    report("S3", "h(0.8,0.2)/h(0.5,0.5)=%.6f expect mu ratio %.6f dev=%.3e"
           % (ratio, expect, s3), s3 < 1e-8)

    # S4 替身：只取 T00 供源 -> TT 严格零
    T_only00 = np.zeros((3, 3, t.size))
    for i in range(3):
        T_only00[i, i] = M
    s4 = np.max(np.abs(tt_project(T_only00, n)))
    report("S4", "T00-only max|TT| = %.3e (must be 0)" % s4, s4 < 1e-15)

    # S5 离散注入的等效延迟（零阶保持，采样周期 = 四极周期/32）
    ts = T2 / 32.0
    tk = np.arange(0.0, t[-1], ts)
    x1k, x2k, _ = orbit(M1, M2, a, tk)
    QTTk = tt_project(quadrupole(M1, x1k, M2, x2k), n)
    tc = tk + ts / 2.0
    x1c, x2c, _ = orbit(M1, M2, a, tc)
    Qc = tt_project(quadrupole(M1, x1c, M2, x2c), n)
    f2 = 2.0 * w
    ph_ref = np.angle(np.sum(Qc[0, 0] * np.exp(-1j * f2 * tc)))
    ph_zoh = np.angle(np.sum(QTTk[0, 0] * np.exp(-1j * f2 * tc)))
    dphi = np.angle(np.exp(1j * (ph_zoh - ph_ref)))
    dtau = -dphi / f2
    ratio_delay = dtau / (ts / 2.0)
    report("S5", "ZOH delay=%.6e expect ts/2=%.6e ratio=%.6f"
           % (dtau, ts / 2.0, ratio_delay), abs(ratio_delay - 1.0) < 2e-2)

    # S6 报告级：功率对 v 的标度（每档自建整数周期时间轴）
    vs = np.array([0.10, 0.14, 0.20, 0.28])
    powers = []
    for vv in vs:
        aa = M / vv ** 2
        t2, w2, _ = time_axis(M1, M2, aa)
        xx1, xx2, _ = orbit(M1, M2, aa, t2)
        d3 = d3_fft(tt_project(quadrupole(M1, xx1, M2, xx2), n), t2)
        powers.append(np.mean(np.sum(d3 * d3, axis=(0, 1))) / 5.0)
    powers = np.array(powers)
    slope = np.polyfit(np.log(vs), np.log(powers), 1)[0]
    report("S6", "d log P / d log v = %.4f (expect 10)" % slope, abs(slope - 10.0) < 0.2)

    # ---- 图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.6))
        seg = slice(0, 512)
        tt = t[seg] * w / np.pi
        ax[0, 0].plot(tt, QTT[0, 0, seg], lw=1.2, label=r"$Q^{TT}_{xx}$")
        ax[0, 0].plot(tt, QTT[1, 1, seg], lw=1.2, label=r"$Q^{TT}_{yy}$")
        ax[0, 0].plot(tt, QTT[0, 1, seg], lw=1.2, label=r"$Q^{TT}_{xy}$")
        ax[0, 0].set_xlabel(r"$t\,\omega/\pi$")
        ax[0, 0].set_ylabel("quadrupole")
        ax[0, 0].set_title("(a) TT-projected quadrupole")
        ax[0, 0].legend(fontsize=8)

        ax[0, 1].plot(tt, d3QTT[0, 0, seg], lw=1.2, label=r"$\dddot Q^{TT}_{xx}$")
        ax[0, 1].plot(tt, d3QTT[0, 1, seg], lw=1.2, label=r"$\dddot Q^{TT}_{xy}$")
        ax[0, 1].set_xlabel(r"$t\,\omega/\pi$")
        ax[0, 1].set_ylabel("third derivative")
        ax[0, 1].set_title("(b) radiation amplitude (circular)")
        ax[0, 1].legend(fontsize=8)

        labels = ["(0.5,0.5)", "(0.8,0.2)", "T00 only"]
        vals = [amp / amp, ratio, s4 / max(amp, 1e-300)]
        ax[1, 0].bar(labels, vals, width=0.5)
        ax[1, 0].set_ylabel("normalized amplitude")
        ax[1, 0].set_title("(c) mu scaling and the T00-only proxy")

        ax[1, 1].plot(t[:480] * w / np.pi, QTT[0, 0, :480], lw=1.4, label="continuous")
        ax[1, 1].step(tk[:60] * w / np.pi, QTTk[0, 0, :60], where="post", lw=1.2,
                      label="write-by-write (ZOH)")
        ax[1, 1].set_xlabel(r"$t\,\omega/\pi$")
        ax[1, 1].set_ylabel(r"$Q^{TT}_{xx}$")
        ax[1, 1].set_title("(d) discrete injection: half-beat delay, ratio %.4f" % ratio_delay)
        ax[1, 1].legend(fontsize=8)

        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p994_tt_source.png", dpi=150)
        print("figure saved: images/p994_tt_source.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("analytic 4 mu a^2 w^3 = %.8e ; numeric %.8e ; rel dev %.2e"
          % (amp_ana, amp, abs(amp / amp_ana - 1.0)))
    print("h_+ amplitude 2*amp/r at r=1e3: %.6e" % (2.0 * amp_ana / 1e3))
    print("P analytic 32/5 mu^2 M^3/a^5 = %.8e ; numeric(a=10) %.8e"
          % (32.0 / 5.0 * mu ** 2 * M ** 3 / a ** 5, powers[2]))
    print("four-quadrupole periods covered: 8 ; samples per quad period: %d" % (2048 // 8))
    print("-" * 78)
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
