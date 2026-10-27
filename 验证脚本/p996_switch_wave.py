#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 996 号：换挡线的波传播意涵。

同一方程两档共形因子（M=N 共形、M=1 径向）在史瓦西剖面 N^2=1-1/r 上的相速、
停滞与近界堆积。设计与理论期望见
内部草稿/判据设计-换挡线的波传播意涵：共形与径向两档的相速、停滞与反射（第996号）.md

方程取第 985 号守恒形式：u_tt = (N/M^3 r^2) d/dr [N M r^2 u_r]，c_eff = N/M。
相速用多点到达时刻（相位）测量；不用峰值幅度，因球坐标 1/r 放大把幅度峰往内拉。
"""
import numpy as np

FAIL = []
R_MIN, R_MAX, NR = 1.002, 20.0, 4000
PROBES = [9.0, 8.0, 7.0, 6.0, 5.0, 4.5, 4.0, 3.5, 3.0, 2.5, 2.0, 1.6, 1.3]


def grid():
    dr = (R_MAX - R_MIN) / NR
    rc = R_MIN + (np.arange(NR) + 0.5) * dr
    rf = R_MIN + (np.arange(NR) + 1.0) * dr
    return rc, rf, dr


def nprof(r):
    return np.sqrt(np.maximum(1.0 - 1.0 / r, 1e-14))


def run(kind, nsteps=20000, flat=False, r0=10.0, sigma=0.55):
    rc, rf, dr = grid()
    dt = 0.3 * dr
    if flat:
        Nc = Mc = np.ones_like(rc)
        Nf = Mf = np.ones_like(rf)
    else:
        Nc = nprof(rc)
        Nf = nprof(rf)
        Mc = Nc if kind == "conf" else np.ones_like(rc)
        Mf = Nf if kind == "conf" else np.ones_like(rf)
    A = Nf * Mf * rf ** 2
    u = np.exp(-((rc - r0) ** 2) / (2 * sigma ** 2))
    ur = -((rc - r0) / sigma ** 2) * u
    ut = ur.copy()
    flux = A * np.gradient(u, dr)
    utt = Nc / (Mc ** 3 * rc ** 2) * np.gradient(flux, dr)
    u_prev = u - dt * ut + 0.5 * dt ** 2 * utt

    ipr = [int(np.argmin(np.abs(rc - p))) for p in PROBES]
    traces = np.zeros((len(PROBES), nsteps))
    for step in range(nsteps):
        flux = A * np.gradient(u, dr)
        utt = Nc / (Mc ** 3 * rc ** 2) * np.gradient(flux, dr)
        u_next = 2 * u - u_prev + dt ** 2 * utt
        u_prev, u = u, u_next
        traces[:, step] = u[ipr]
    t = (np.arange(nsteps) + 1) * dt
    return rc, Nc, Mc, dr, dt, t, traces, u


def arrival_times(t, traces):
    """每个观测点取 |u| 的第一个显著峰（入射峰，忽略内界反射峰）。"""
    from scipy.signal import find_peaks
    out = []
    for k in range(traces.shape[0]):
        s = np.abs(traces[k])
        pk, props = find_peaks(s, prominence=0.25 * s.max())
        if pk.size == 0:
            out.append(np.nan)
            continue
        # 取第一个 prominence 达到最大 prominence 一半的峰
        ipk = pk[np.argmax(props["prominences"] >= 0.5 * props["prominences"].max())]
        out.append(t[ipk])
    return np.array(out)


def local_speeds(r, tt):
    v, rr = [], []
    for i in range(len(r) - 1):
        if np.isnan(tt[i]) or np.isnan(tt[i + 1]):
            continue
        dtt = tt[i + 1] - tt[i]
        if dtt <= 0:
            continue
        v.append((r[i] - r[i + 1]) / dtt)
        rr.append(0.5 * (r[i] + r[i + 1]))
    return np.array(rr), np.array(v)


def report(tag, value, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, value))
    if not ok:
        FAIL.append(tag)


def main():
    print("=" * 78)
    print("第 996 号：换挡线的波传播意涵（Schwarzschild N^2=1-1/r）")
    print("=" * 78)
    r = np.array(PROBES)

    # 共形档
    rc, Nc, Mc, dr, dt, t, tr, uend = run("conf")
    tt_c = arrival_times(t, tr)
    rr_c, vv_c = local_speeds(r, tt_c)
    v_c = np.median(vv_c) if vv_c.size else np.nan
    report("S1", "conformal local speed median=%.5f spread=[%.4f,%.4f] (expect 1)"
           % (v_c, vv_c.min() if vv_c.size else np.nan, vv_c.max() if vv_c.size else np.nan),
           abs(v_c - 1.0) < 0.05)

    # 径向档
    rc2, Nc2, Mc2, _, _, t2, tr2, uend2 = run("rad")
    tt_r = arrival_times(t2, tr2)
    rr_r, vv_r = local_speeds(r, tt_r)
    ratios = []
    for i in range(len(rr_r)):
        nr = float(nprof(rr_r[i]))
        ratios.append(vv_r[i] / nr)
    ratios = np.array(ratios)
    med = np.median(ratios) if ratios.size else np.nan
    report("S2", "radial v/N: n=%d median=%.4f range=[%.3f,%.3f]"
           % (ratios.size, med, ratios.min() if ratios.size else np.nan,
              ratios.max() if ratios.size else np.nan),
           (ratios.size >= 3) and (0.9 <= med <= 1.1))

    # S3 共形档到达时间
    ok3 = np.all(np.isfinite(tt_c))
    report("S3", "conformal arrival times finite at all %d probes: %s ; t(1.3)=%.3f"
           % (len(r), ok3, tt_c[-1] if np.isfinite(tt_c[-1]) else np.nan), ok3)

    # S4 平直档
    rc4, _, _, _, _, t4, tr4, _ = run("conf", flat=True)
    tt_f = arrival_times(t4, tr4)
    _, vv_f = local_speeds(r, tt_f)
    v_f = np.median(vv_f) if vv_f.size else np.nan
    report("S4", "flat proxy speed median=%.5f (expect 1, no structure)" % v_f,
           abs(v_f - 1.0) < 0.05)

    # S5 深度档：径向档在近视界各点的 v/N
    deep = [(rr, va) for rr, va in zip(rr_r, vv_r) if rr < 3.0]
    s5 = []
    for rr_i, vv_i in deep:
        s5.append((rr_i, float(nprof(rr_i)), vv_i / float(nprof(rr_i))))
    print("S5  radial deep probes (r, N, v/N): " + ", ".join(
        "(%.2f, %.3f, %.3f)" % x for x in s5))
    ok5 = len(s5) >= 2 and all(0.8 <= x[2] <= 1.2 for x in s5)
    report("S5", "deep probes count=%d ; v/N stays near 1 in computable domain" % len(s5), ok5)

    # S6 停滞：径向档末态波包位置 vs 共形档
    def centroid(u):
        w = np.abs(u) ** 2
        return float(np.sum(rc * w) / max(np.sum(w), 1e-300))

    c_cent = centroid(uend)
    r_cent = centroid(uend2)
    report("S6", "end-state centroid: conformal %.3f vs radial %.3f (radial piles up near horizon)"
           % (c_cent, r_cent), r_cent < c_cent)

    print("-" * 78)
    print("conformal arrival (r, t): " + ", ".join(
        "(%.1f, %.2f)" % (r[i], tt_c[i]) for i in range(len(r)) if np.isfinite(tt_c[i])))
    print("radial arrival (r, t): " + ", ".join(
        "(%.1f, %.2f)" % (r[i], tt_r[i]) for i in range(len(r)) if np.isfinite(tt_r[i])))
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.6))

        ax[0, 0].plot(r, tt_c, "o-", ms=4, lw=1.3, label="conformal (M=N)")
        ax[0, 0].plot(r, tt_r, "s-", ms=4, lw=1.3, label="radial (M=1)")
        ax[0, 0].plot(r, 10.0 - r, "k--", lw=1.0, label="light speed line")
        ax[0, 0].set_xlabel("r")
        ax[0, 0].set_ylabel("arrival time")
        ax[0, 0].set_title("(a) arrival time vs radius")
        ax[0, 0].legend(fontsize=8)

        rr_g = np.linspace(1.05, 12.0, 400)
        ax[0, 1].plot(rr_g, nprof(rr_g), "k--", lw=1.0, label="N(r)")
        ax[0, 1].plot(rr_c, vv_c, "o", ms=4, label="conformal measured")
        ax[0, 1].plot(rr_r, vv_r, "s", ms=4, label="radial measured")
        ax[0, 1].set_xlabel("r")
        ax[0, 1].set_ylabel("local speed")
        ax[0, 1].set_title("(b) local speed: 1 vs N")
        ax[0, 1].legend(fontsize=8)

        ax[1, 0].plot(rc, uend, lw=1.4, label="conformal end state")
        ax[1, 0].plot(rc2, uend2, lw=1.4, label="radial end state")
        ax[1, 0].set_xlim(0.8, 20.0)
        ax[1, 0].set_xlabel("r")
        ax[1, 0].set_ylabel("u")
        ax[1, 0].set_title("(c) end state: radial piles up near r=1")
        ax[1, 0].legend(fontsize=8)

        i13 = int(np.argmin(np.abs(r - 1.3)))
        ax[1, 1].semilogy(t[:3000], np.abs(tr[i13, :3000]), lw=1.2, label="conformal at r=1.3")
        ax[1, 1].semilogy(t2[:3000], np.abs(tr2[i13, :3000]), lw=1.2, label="radial at r=1.3")
        ax[1, 1].set_xlabel("t")
        ax[1, 1].set_ylabel("|u| at r=1.3")
        ax[1, 1].set_title("(d) near-horizon record")
        ax[1, 1].legend(fontsize=8)

        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p996_switch_wave.png", dpi=150)
        print("figure saved: images/p996_switch_wave.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)


if __name__ == "__main__":
    main()
