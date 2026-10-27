#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 999 号：端到端源驱动波传播。

把第 994 号的四极源放进三维波方程，测远场的振幅、频率与推迟相位。
设计与理论期望见 内部草稿/判据设计-端到端源驱动波传播：从994号的源到远场读数（第999号）.md
"""
import numpy as np

FAIL = []
N3 = 96
HH = 0.5
DT = 0.3 * HH
R0 = 24.0


def lap6(u, h):
    out = np.zeros_like(u)
    out[1:-1, 1:-1, 1:-1] = (
        u[2:, 1:-1, 1:-1] + u[:-2, 1:-1, 1:-1]
        + u[1:-1, 2:, 1:-1] + u[1:-1, :-2, 1:-1]
        + u[1:-1, 1:-1, 2:] + u[1:-1, 1:-1, :-2]
        - 6.0 * u[1:-1, 1:-1, 1:-1]
    ) / (h * h)
    return out


def damp(u, width=12, strength=0.20):
    """二次渐进吸收层，前端弱后端强，压低反射。"""
    for ax in range(3):
        for k in range(width):
            f = 1.0 - strength * ((width - k) / float(width)) ** 2
            lo = [slice(None)] * 3
            lo[ax] = k
            u[tuple(lo)] *= f
            hi = [slice(None)] * 3
            hi[ax] = N3 - 1 - k
            u[tuple(hi)] *= f


def report(tag, value, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, value))
    if not ok:
        FAIL.append(tag)


def main():
    print("=" * 78)
    print("第 999 号：端到端源驱动波传播（%d^3, h=%.2f）" % (N3, HH))
    print("=" * 78)
    M, a = 1.0, 2.0
    mu = 0.25
    w = np.sqrt(M / a ** 3)
    h0 = 4.0 * mu * M / a
    src_amp = 4.0 * np.pi * h0 / HH ** 3
    ic = N3 // 2
    xg = -R0 + (np.arange(N3) + 0.5) * HH
    zc = xg[ic]
    probes = {8: 16, 12: 24, 16: 32}

    # ---- S1 平直档标定：无源外行波包的到达 ----
    u = np.zeros((N3, N3, N3))
    up = np.zeros((N3, N3, N3))
    z0 = zc - 4.0
    prof = np.exp(-((xg - z0) ** 2) / (2 * 0.9 ** 2))
    u[ic, ic, :] = prof
    up[ic, ic, :] = np.exp(-((xg - (z0 - 0.35)) ** 2) / (2 * 0.9 ** 2))
    t = 0.0
    dt = DT
    reach = {}
    nst = 1200
    trk = {r_: [] for r_ in probes}
    for step in range(nst):
        lap = lap6(u, HH)
        un = 2 * u - up + dt * dt * lap
        up, u = u, un
        damp(u)
        t += dt
        for r_, koff in probes.items():
            trk[r_].append(u[ic, ic, ic + koff])
    for r_, koff in probes.items():
        arr = np.array(trk[r_])
        reach[r_] = (np.argmax(np.abs(arr)) + 1) * dt
    s1 = [reach.get(r_, np.nan) - 8.0 for r_ in probes]
    ok1 = all((not np.isnan(x)) and abs(x) < 1.0 for x in s1)
    report("S1", "calibration arrival minus geometric (t-8): " + ", ".join(
        "r=%d %.3f" % (r_, reach.get(r_, np.nan) - 8.0) for r_ in probes), ok1)

    # ---- S2/S3/S4 源驱动 ----
    u = np.zeros((N3, N3, N3))
    up = np.zeros((N3, N3, N3))
    nsteps = 2400
    rec = {r_: np.zeros(nsteps) for r_ in probes}
    t = 0.0
    for step in range(nsteps):
        lap = lap6(u, HH)
        utt = lap
        utt[ic, ic, ic] += src_amp * np.cos(2.0 * w * t)
        un = 2 * u - up + dt * dt * utt
        up, u = u, un
        damp(u)
        t += dt
        for r_, koff in probes.items():
            rec[r_][step] = 0.5 * (u[ic, ic, ic + koff] + u[ic, ic, ic - koff])
    tt = (np.arange(nsteps) + 1) * dt

    lo = nsteps // 2
    amps = {r_: np.max(np.abs(rec[r_][lo:])) * r_ for r_ in probes}
    ratio10 = amps[12] / h0
    spread = max(amps.values()) / min(amps.values())
    report("S2", "r*u/h0: " + ", ".join("%d:%.4f" % (r_, amps[r_] / h0) for r_ in probes)
           + " ; spread %.4f" % spread, abs(ratio10 - 1.0) < 0.05 and spread < 1.10)

    # S3 相位（最小二乘拟合 A cos(2wt) + B sin(2wt)）
    seg = rec[12][lo:]
    tseg = tt[lo:]
    C = np.cos(2 * w * tseg)
    S = np.sin(2 * w * tseg)
    A = np.dot(seg, C)
    B = np.dot(seg, S)
    ph = np.arctan2(B, A)
    ph_exp = -2 * w * 10.0
    dph = np.angle(np.exp(1j * (ph - ph_exp)))
    report("S3", "fitted 2w phase = %.4f, retarded = %.4f, diff = %.4f rad"
           % (ph, np.angle(np.exp(1j * ph_exp)), dph), abs(dph) < 0.15)

    # S4 频率结构
    win = seg * np.hanning(seg.size)
    sp = np.abs(np.fft.rfft(win))
    fr = np.fft.rfftfreq(seg.size, d=dt) * 2 * np.pi
    i2 = int(np.argmin(np.abs(fr - 2 * w)))
    i1 = int(np.argmin(np.abs(fr - w)))
    p2 = sp[max(i2 - 1, 0):i2 + 2].max()
    p1 = sp[max(i1 - 1, 0):i1 + 2].max()
    report("S4", "spectrum 2w/w = %.1f, 2w peak at %.4f (target %.4f)"
           % (p2 / max(p1, 1e-30), fr[i2], 2 * w), p2 > 100 * p1)

    # ---- S5 弱场背景修正（报告级） ----
    rs = 0.5
    u = np.zeros((N3, N3, N3))
    up = np.zeros((N3, N3, N3))
    t = 0.0
    rec2 = np.zeros(nsteps)
    xs = xg[:, None, None]
    ys = xg[None, :, None]
    zs = xg[None, None, :] - zc
    rr3 = np.sqrt((xs - zc) ** 2 + (ys - zc) ** 2 + zs ** 2)
    Nloc = np.sqrt(np.maximum(1.0 - rs / np.maximum(rr3, 2.0), 1e-3))
    fac = 1.0 / (Nloc ** 2)
    for step in range(nsteps):
        lap = lap6(u, HH) * fac
        utt = lap
        utt[ic, ic, ic] += src_amp * np.cos(2.0 * w * t)
        un = 2 * u - up + dt * dt * utt
        up, u = u, un
        damp(u)
        t += dt
        rec2[step] = u[ic, ic, ic - probes[12]]
    amp_bg = np.max(np.abs(rec2[lo:])) * 10.0
    rel = amp_bg / amps[12] - 1.0
    print("S5  weak-field background (rs=%.2f, N^2>=%.3f): r*u = %.6f vs flat %.6f, rel %.3e"
          % (rs, Nloc.min() ** 2, amp_bg, amps[12], rel))

    print("-" * 78)
    print("params: M=%.2f a=%.2f mu=%.3f w=%.4f h0=%.4f src_amp=%.3f"
          % (M, a, mu, w, h0, src_amp))
    print("2w period %.4f ; probes at r=%s" % (2 * np.pi / (2 * w), sorted(probes)))
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.4))
        for r_ in probes:
            ax[0, 0].plot(tt, rec[r_], lw=0.7, label="r=%d" % r_)
        ax[0, 0].set_xlabel("t")
        ax[0, 0].set_ylabel("u")
        ax[0, 0].set_title("(a) far-field records")
        ax[0, 0].legend(fontsize=8)

        for r_ in probes:
            ax[0, 1].plot(tt[lo:], rec[r_][lo:] * r_, lw=0.9, label="r=%d" % r_)
        ax[0, 1].axhline(h0, color="k", ls="--", lw=0.8)
        ax[0, 1].axhline(-h0, color="k", ls="--", lw=0.8)
        ax[0, 1].set_xlabel("t")
        ax[0, 1].set_ylabel("r*u")
        ax[0, 1].set_title("(b) r*u collapses to h0=%.3f" % h0)
        ax[0, 1].legend(fontsize=8)

        ax[1, 0].semilogy(fr, sp, lw=1.0)
        ax[1, 0].axvline(2 * w, color="k", ls="--", lw=0.8)
        ax[1, 0].axvline(w, color="r", ls=":", lw=0.8)
        ax[1, 0].set_xlabel("angular freq")
        ax[1, 0].set_ylabel("|FFT|")
        ax[1, 0].set_title("(c) spectrum: 2w dominant")

        ax[1, 1].plot(tt[lo:], rec2[lo:] * 10.0, lw=0.9, label="weak-field bg")
        ax[1, 1].plot(tt[lo:], rec[12][lo:] * 10.0, lw=0.9, label="flat")
        ax[1, 1].set_xlabel("t")
        ax[1, 1].set_ylabel("r*u at r=10")
        ax[1, 1].set_title("(d) background correction rel %.2e" % rel)
        ax[1, 1].legend(fontsize=8)

        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p999_end_to_end.png", dpi=150)
        print("figure saved: images/p999_end_to_end.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)


if __name__ == "__main__":
    main()
