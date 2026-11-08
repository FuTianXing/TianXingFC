#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1413 号：椭变环的 m=±2 辐射与偏振签名。

图样转动 R(phi,t)=R0(1+eps cos(2phi - w t))，判圆偏振的源侧条件、
螺旋度手性、一倍频与线性标度。
设计与理论期望见 内部草稿/判据设计-椭变环的m2辐射与偏振签名（第1413号）.md

单位 G = c = 1。环在 x-y 平面、z 为环轴。
"""
import numpy as np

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
    print("第 1413 号：椭变环的 m=±2 辐射与偏振签名")
    print("=" * 78)

    L = 9.6
    N = 128
    X, Y, Z, dx = make_grid(N, L)
    RHO = np.hypot(X, Y)
    PHI = np.arctan2(Y, X)
    WD = X ** 2 - Y ** 2
    WX = X * Y
    NT = 64
    NPER = 4
    R0, eps, w, width = 4.0, 0.1, 0.5, 0.5
    vol = dx ** 3

    def series(pattern, eps_, NT_=NT, w_=w):
        t = np.arange(NT_) * (NPER * 2.0 * np.pi / w_) / NT_
        d = np.empty(NT_)
        x = np.empty(NT_)
        for k, tk in enumerate(t):
            if pattern == "ellip":
                Rt = R0 * (1.0 + eps_ * np.cos(2.0 * PHI - w_ * tk))
            elif pattern == "ellip_rev":
                Rt = R0 * (1.0 + eps_ * np.cos(2.0 * PHI + w_ * tk))
            elif pattern == "breath":
                Rt = R0 * (1.0 + eps_ * np.cos(w_ * tk))
            else:
                raise ValueError(pattern)
            rho = (R0 / Rt) * np.exp(-0.5 * ((RHO - Rt) ** 2 + Z ** 2) / width ** 2)
            d[k] = float(np.sum(rho * WD)) * vol
            x[k] = float(np.sum(rho * WX)) * vol
        return t, d, x

    def fund(x, NT_=NT, k=NPER):
        return np.fft.rfft(x - x.mean())[k]

    def purity(hp, hx, NT_=NT, k=NPER):
        z = hp + 1j * hx
        Z = np.fft.fft(z - z.mean())
        pos, neg = abs(Z[k]), abs(Z[NT_ - k])
        return (pos - neg) / max(pos + neg, 1e-300), pos, neg

    # ---------------- 主档：正转 ----------------
    t, d, xq = series("ellip", eps)
    a_d, a_x = fund(d), fund(xq)
    ratio_dx = abs(a_d) / abs(2.0 * a_x)
    ph_dx = abs(np.angle(a_d / (2.0 * a_x)))
    report("J1", "|Delta|/|2Qxy| = %.6f（期望 1）；相位差 %.6f rad（期望 pi/2=1.5708）"
           % (ratio_dx, ph_dx),
           abs(ratio_dx - 1.0) < 0.03 and abs(ph_dx - np.pi / 2.0) < 0.05)

    hp = 0.5 * d
    hx = xq
    a_p, a_c = fund(hp), fund(hx)
    ratio_pc = abs(a_p) / abs(a_c)
    ph_pc = abs(np.angle(a_p / a_c))
    report("J2", "|h+|/|hx| = %.6f（期望 1）；相位差 %.6f rad"
           % (ratio_pc, ph_pc),
           abs(ratio_pc - 1.0) < 0.03 and abs(ph_pc - np.pi / 2.0) < 0.05)

    pur, pos, neg = purity(hp, hx)
    report("J3", "螺旋度纯度 = %.6f（须 >0.99）；正频 %.3e 负频 %.3e"
           % (pur, pos, neg), abs(pur) > 0.99)

    # ---------------- J4 反转 ----------------
    _, d_r, x_r = series("ellip_rev", eps)
    pur_r, pos_r, neg_r = purity(0.5 * d_r, x_r)
    report("J4", "反转后纯度 = %.6f（须 <-0.99，与前档反号）" % pur_r,
           pur_r * pur < 0 and abs(pur_r) > 0.99)

    # ---------------- J5 主频 ----------------
    spec = np.abs(np.fft.rfft(hp - hp.mean()))
    k_peak = int(np.argmax(spec[1:]) + 1)
    report("J5", "辐射谱峰 bin=%d（轴 omega，期望 %d，非二倍频 %d）"
           % (k_peak, NPER, 2 * NPER), k_peak == NPER)

    # ---------------- J6 线性标度 ----------------
    ratios = []
    for ep in (0.05, 0.10, 0.15):
        _, dd, xx = series("ellip", ep, NT_=32)
        ratios.append(abs(fund(dd, 32, NPER)) / abs(fund(xx, 32, NPER)) / 2.0)
    spread = (max(ratios) - min(ratios)) / np.mean(ratios)
    report("J6", "三档 eps 的 |h+|/|hx| = %s；极差 %.4f（限 0.05）"
           % (["%.6f" % r for r in ratios], spread), spread < 0.05)

    # ---------------- J7 呼吸对照 ----------------
    _, d_b, x_b = series("breath", eps)
    # 呼吸（m=0）沿轴：Delta 与 Qxy 均严格零
    amp_b = max(abs(fund(d_b)), abs(fund(x_b)))
    amp_e = max(abs(a_d), abs(a_x))
    report("J7", "呼吸环沿轴幅度 %.2e（须 <1e-13 相对）；椭变环 %.3e（须非零）"
           % (amp_b / max(amp_e, 1e-300), amp_e),
           amp_b / max(amp_e, 1e-300) < 1e-13 and amp_e > 1e-6)

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(2, 2, figsize=(10.6, 7.4))

        tt = t / (2.0 * np.pi / w)
        ax[0, 0].plot(tt, d / abs(d).max(), lw=1.4, label=r"$\Delta=Q_{xx}-Q_{yy}$")
        ax[0, 0].plot(tt, 2.0 * xq / abs(2.0 * xq).max(), lw=1.4,
                      label=r"$2Q_{xy}$")
        ax[0, 0].set_xlabel("图样周期")
        ax[0, 0].set_ylabel("归一化四极矩")
        ax[0, 0].set_title("(a) 源侧圆偏振条件：等幅、正交")
        ax[0, 0].legend(fontsize=8)

        ax[0, 1].plot(hp / abs(hp).max(), hx / abs(hx).max(), lw=1.4)
        ax[0, 1].set_xlabel(r"$h_+$（归一）")
        ax[0, 1].set_ylabel(r"$h_\times$（归一）")
        ax[0, 1].set_title("(b) 偏振轨迹：圆")

        spec = np.abs(np.fft.rfft(hp - hp.mean()))
        fb = np.fft.rfftfreq(NT, d=(NPER * 2.0 * np.pi / w) / NT) / w
        ax[1, 0].plot(fb, spec, "o-")
        ax[1, 0].set_xlim(0, 3)
        ax[1, 0].set_xlabel(r"频率 / $\omega$")
        ax[1, 0].set_ylabel("幅度")
        ax[1, 0].set_title(r"(c) 一倍频辐射（非 $2\omega$）")

        ax[1, 1].bar(["正转", "反转"], [pur, pur_r], width=0.5)
        ax[1, 1].axhline(0.0, color="k", lw=0.8)
        ax[1, 1].set_ylabel("螺旋度纯度")
        ax[1, 1].set_title("(d) 手性随图样转向翻转")

        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p1413_elliptic_ring.png", dpi=150)
        print("figure saved: images/p1413_elliptic_ring.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
