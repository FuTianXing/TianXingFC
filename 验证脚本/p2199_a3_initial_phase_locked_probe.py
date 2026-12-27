# -*- coding: utf-8 -*-
"""
p2199_a3_initial_phase_locked_probe.py -- A=3 格距收敛的初时锁相外推探针（判据第 2199 号）

背景：第 2192 号在 A=1/1.5/2 用早时 4 过零协议得至少二阶收敛；第 2197 号预审发现
A=3 时该单频协议窗依赖 3.05%，噪声压过 N=32/48 细格差（5.2e-6），判协议设计失效。
本轮重立探针：过零点用 4 点三次插值求根，半周期序列 T_k=t_{k+1}-t_k（k=0..m-1）
拟合 3 次多项式外推 k=0 得初时半周期 T_0，定义初时锁相频率 w0=pi/T_0。
它锁在初相过零相位、外推到 t->0，不随取窗长度 m 漂移；G=(w0-w_L)/(A^2 k^3)。

判据（先于实现写死）：
  S1(a) 约化冒烟：A=3, N=8, T=5 三维与 1D 约化 Q(t) 最大差 <1e-12。
  S1(b) 线性规则恒真对照：A=3, N=32, nonlinear=False 时 |G|<1e-6。
  S1(c) 与第 2192 号旧协议一致：A=2, N=32 新旧 G 相对差 <1e-3。
  S1(d) 步长对照：A=3, N=32，dt=0.005 与 0.0025 的 |dG|<1e-6。
  S1(e) 多频交叉：A=3, N=32，短窗 T_w=32 的 (1,3,5) 次谐波最小二乘主频与 w0
        相对差 <1e-4（慢调制使长窗拟合漂移，只作短窗交叉核对）。
  S2(a) 协议稳定性：A=3, N=32 与 N=48，主族 m in {8,10,12,16} x p in {3,4}
        的 G 相对散布 <2e-4。
  S2(b) 扩窗稳定：同族 m=20 时相对散布 <5e-4。
  C1 格距收敛：A=3，N=24/32/48/64/96，四段割线斜率绝对值 S_i 满足
     S_{i+1}/S_i <1.05（至少二阶；N=16 粗格不在渐近区，只报读数）。
  C2 外推系数：A=3，最细三档 N=48/64/96 线性外推 g0，|g0/(-3/64)-1|<5e-4。
  C3 信噪比：|G32-G48| / (N=32 主族协议散布的绝对值) >10。
  C4 A^2 标度：A=2 同法外推 g0 与 A=3 的 g0 相对差 <5e-4。
边界：只判 A=3 初时锁相外推探针可行与格距二阶收敛；不改 M3 整链定级与 2197 号
结论（单频过零协议失效仍成立，本探针是替代方案）；A=4 初值试探中慢调制已使
gap 序列非单峰曲率，初时多项式外推未验，留待更高阶/更短时探针另轮。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = "D:/software/TianXingFC/images/p2199_a3_initial_phase_locked_probe.png"
G0 = -3.0 / 64.0
PASS, FAIL = [], []


def report(name, ok, detail):
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def accel3(theta, nonlinear=True):
    out = np.zeros_like(theta)
    for ax in range(3):
        fwd = np.roll(theta, -1, axis=ax) - theta
        bwd = theta - np.roll(theta, 1, axis=ax)
        out += (np.sin(fwd) - np.sin(bwd)) if nonlinear else (fwd - bwd)
    return out


def evolve3d_axial(N, A, dt=0.005, T=5.0, nonlinear=True):
    x = np.arange(N)
    KX, KY, KZ = np.meshgrid(2 * np.pi * x / N, 0 * x, 0 * x, indexing="ij")
    W = np.cos(KX)
    th = A * W
    v = np.zeros_like(th)
    nstep = int(round(T / dt))
    Q = np.empty(nstep + 1)
    Q[0] = 2.0 * float(np.sum(th * W)) / N ** 3
    for s in range(nstep):
        v += 0.5 * dt * accel3(th, nonlinear)
        th += dt * v
        v += 0.5 * dt * accel3(th, nonlinear)
        Q[s + 1] = 2.0 * float(np.sum(th * W)) / N ** 3
    return Q


def evolve1(N, A, dt=0.005, T=388.0, nonlinear=True):
    ns = np.arange(N)
    W = np.cos(2 * np.pi * ns / N)
    th = A * W
    v = np.zeros_like(th)
    nstep = int(round(T / dt))
    Q = np.empty(nstep + 1)
    Q[0] = 2.0 * float(np.sum(th * W)) / N
    for s in range(nstep):
        f = (np.sin(np.roll(th, -1) - th) - np.sin(th - np.roll(th, 1))) if nonlinear else \
            (np.roll(th, -1) - th - (th - np.roll(th, 1)))
        v += 0.5 * dt * f
        th += dt * v
        f = (np.sin(np.roll(th, -1) - th) - np.sin(th - np.roll(th, 1))) if nonlinear else \
            (np.roll(th, -1) - th - (th - np.roll(th, 1)))
        v += 0.5 * dt * f
        Q[s + 1] = 2.0 * float(np.sum(th * W)) / N
    return Q


def crossings_cubic(t, Q):
    zc = []
    for i in range(1, len(Q) - 2):
        if Q[i] * Q[i + 1] < 0:
            xs = np.array([t[i - 1], t[i], t[i + 1], t[i + 2]])
            ys = np.array([Q[i - 1], Q[i], Q[i + 1], Q[i + 2]])
            c = np.polyfit(xs - xs[1], ys, 3)
            dt = xs[2] - xs[1]
            grid = np.linspace(-dt, 2 * dt, 100)
            vals = np.polyval(c, grid)
            kk = np.where(vals[:-1] * vals[1:] <= 0)[0]
            if len(kk) == 0:
                continue
            x = grid[kk[0]] + (grid[kk[0] + 1] - grid[kk[0]]) * (-vals[kk[0]] / (vals[kk[0] + 1] - vals[kk[0]]))
            for _ in range(8):
                x -= np.polyval(c, x) / np.polyval(np.polyder(c), x)
            zc.append(xs[1] + x)
    return np.array(zc)


def wlin(N):
    return float(np.sqrt(2.0 * (1.0 - np.cos(2 * np.pi / N))))


def G_new(zc, N, A, m=12, p=3):
    g = np.diff(zc)[:m]
    k = np.arange(m)
    T0 = float(np.polyval(np.polyfit(k, g, p), 0.0))
    w0 = np.pi / T0
    k0 = 2 * np.pi / N
    return (w0 - wlin(N)) / (A ** 2 * k0 ** 3), w0, T0


def G_old(zc, N, A, nc=4):
    slope = np.polyfit(np.arange(nc), zc[:nc], 1)[0]
    w = np.pi / slope
    k0 = 2 * np.pi / N
    return (w - wlin(N)) / (A ** 2 * k0 ** 3)


def harmonic_fit(Q, dt, Tw, wguess):
    n = int(Tw / dt) + 1
    tt = np.arange(n) * dt
    y = Q[:n]

    def resid(w):
        cols = [np.ones_like(tt)]
        for h in (1, 3, 5):
            cols += [np.cos(h * w * tt), np.sin(h * w * tt)]
        M = np.vstack(cols).T
        coef = np.linalg.lstsq(M, y, rcond=None)[0]
        return float(np.sum((y - M @ coef) ** 2))

    grid = np.linspace(wguess * 0.97, wguess * 1.03, 121)
    rv = np.array([resid(w) for w in grid])
    ib = int(np.argmin(rv))
    lo = grid[max(0, ib - 2)]
    hi = grid[min(len(grid) - 1, ib + 2)]
    for _ in range(3):
        gg = np.linspace(lo, hi, 41)
        rr = np.array([resid(w) for w in gg])
        ib = int(np.argmin(rr))
        lo = gg[max(0, ib - 2)]
        hi = gg[min(len(gg) - 1, ib + 2)]
    wbest = 0.5 * (lo + hi)
    return float(wbest), float(resid(wbest))


def protocol_spread(zc, N, A, ms=(8, 10, 12, 16), ps=(3, 4)):
    vals16 = np.array([G_new(zc, N, A, m, p)[0] for p in ps for m in ms])
    vals20 = np.array([G_new(zc, N, A, m, p)[0] for p in ps for m in ms + (20,)])
    s16 = (vals16.max() - vals16.min()) / abs(vals16.mean())
    s20 = (vals20.max() - vals20.min()) / abs(vals20.mean())
    return float(s16), float(s20), float(vals16.max() - vals16.min())


def run_s():
    # S1(a)
    Q3 = evolve3d_axial(8, 3.0, T=5.0)
    Q1 = evolve1(8, 3.0, T=5.0)
    d3 = float(np.max(np.abs(Q3 - Q1)))
    report("S1a 约化冒烟", d3 < 1e-12, f"maxdiff={d3:.3e} (thr 1e-12)")

    # S1(b)
    dt = 0.005
    T = 388.0
    t = np.arange(0, T + 1e-9, dt)
    Q = evolve1(32, 3.0, dt=dt, T=T, nonlinear=False)
    zc = crossings_cubic(t, Q)
    Gb, w0b, _ = G_new(zc, 32, 3.0)
    report("S1b 线性规则恒真对照", abs(Gb) < 1e-6, f"G={Gb:.3e} (thr 1e-6)")

    # S1(c)
    Q = evolve1(32, 2.0, dt=dt, T=T)
    zc = crossings_cubic(t, Q)
    Gn, w0n, _ = G_new(zc, 32, 2.0)
    Go = G_old(zc, 32, 2.0)
    rel = abs(Gn - Go) / abs(Go)
    report("S1c 与2192旧协议一致", rel < 1e-3, f"G_new={Gn:.7f} G_old={Go:.7f} rel={rel:.2e} (thr 1e-3)")

    # S1(d)
    Qs = evolve1(32, 3.0, dt=0.005, T=T)
    Gd = G_new(crossings_cubic(t, Qs), 32, 3.0)[0]
    dt2 = 0.0025
    t2 = np.arange(0, T + 1e-9, dt2)
    Q2 = evolve1(32, 3.0, dt=dt2, T=T)
    Gd2 = G_new(crossings_cubic(t2, Q2), 32, 3.0)[0]
    dd = abs(Gd - Gd2)
    report("S1d 步长对照", dd < 1e-6, f"G(dt=.005)={Gd:.8f} G(dt=.0025)={Gd2:.8f} |dG|={dd:.2e} (thr 1e-6)")

    # S1(e) multi-frequency cross-check A=3 N=32 window 32
    Qs = evolve1(32, 3.0, dt=0.005, T=T)
    zcs = crossings_cubic(t, Qs)
    _, w0s, _ = G_new(zcs, 32, 3.0)
    wf, res = harmonic_fit(Qs, 0.005, 32.0, wlin(32))
    relh = abs(wf - w0s) / w0s
    report("S1e 多频交叉核对", relh < 1e-4, f"w_fit={wf:.8f} w0={w0s:.8f} rel={relh:.2e} resid={res:.2e} (thr 1e-4)")
    # diagnostic: Tw=128 drift
    wf128, res128 = harmonic_fit(Qs, 0.005, 128.0, wlin(32))
    print(f"    diag harmonic Tw=128: w={wf128:.8f} rel_to_w0={(wf128-w0s)/w0s:.2e} resid={res128:.2e}")

    # S2 and C3
    d_spreads = {}
    for N in (32, 48):
        Tn = 12 * N
        tn = np.arange(0, Tn + 1e-9, 0.005)
        Qn = evolve1(N, 3.0, T=Tn)
        zcn = crossings_cubic(tn, Qn)
        s16, s20, abs16 = protocol_spread(zcn, N, 3.0)
        d_spreads[N] = (s16, s20, abs16)
        report(f"S2a 协议稳定性(N={N})", s16 < 2e-4, f"N={N} spread(m<=16,p=3/4)={s16:.2e} (thr 2e-4)")
        report(f"S2b 扩窗稳定(N={N})", s20 < 5e-4, f"N={N} spread(m<=20)={s20:.2e} (thr 5e-4)")
    return d_spreads, Gd


def run_c(d_spreads):
    # main A=3 scan
    Ns = (16, 24, 32, 48, 64, 96)
    G3, G3old, W3 = {}, {}, {}
    for N in Ns:
        Tn = 12 * N
        tn = np.arange(0, Tn + 1e-9, 0.005)
        Qn = evolve1(N, 3.0, T=Tn)
        zcn = crossings_cubic(tn, Qn)
        g, w0, _ = G_new(zcn, N, 3.0)
        G3[N] = g
        G3old[N] = G_old(zcn, N, 3.0)
        W3[N] = (w0, len(zcn))
        print(f"    A3 N={N}: G_new={g:.8f} G_old={G3old[N]:.8f} nzc={len(zcn)}")
    # C1 slopes N=24..96
    seq = (24, 32, 48, 64, 96)
    xs = {N: (2 * np.pi / N) ** 2 for N in seq}
    slopes = []
    for a, b in zip(seq[:-1], seq[1:]):
        slopes.append(abs((G3[a] - G3[b]) / (xs[a] - xs[b])))
    ratios = [slopes[i + 1] / slopes[i] for i in range(len(slopes) - 1)]
    okC1 = all(s > 0 for s in slopes) and all(r < 1.05 for r in ratios)
    report("C1 格距收敛至少二阶", okC1,
           f"slopes={['%.6f' % s for s in slopes]} ratios={['%.4f' % r for r in ratios]} (thr <1.05)")

    # C2 extrap last three N=48/64/96 linear
    xs3 = np.array([xs[N] for N in (48, 64, 96)])
    ys3 = np.array([G3[N] for N in (48, 64, 96)])
    c = np.polyfit(xs3, ys3, 1)
    g0 = c[1]
    rel = abs(g0 / G0 - 1)
    report("C2 外推系数", rel < 5e-4, f"g0={g0:.8f} vs -3/64={G0:.8f} rel={rel:.2e} (thr 5e-4)")
    # 4-point extrap diagnostic
    xs4 = np.array([xs[N] for N in (32, 48, 64, 96)])
    ys4 = np.array([G3[N] for N in (32, 48, 64, 96)])
    g04 = float(np.polyfit(xs4, ys4, 1)[1])
    print(f"    diag extrap 32/48/64/96: g0={g04:.8f} rel={abs(g04/G0-1):.2e}")

    # C3 signal / noise
    sig = abs(G3[32] - G3[48])
    noise32 = d_spreads[32][2]
    ratio = sig / noise32
    report("C3 信噪比", ratio > 10.0,
           f"|G32-G48|={sig:.3e}; abs protocol spread N32={noise32:.3e}; ratio={ratio:.1f} (thr 10)")
    oldsig = abs(G3old[32] - G3old[48])
    print(f"    diag old protocol A3: |G32-G48|={oldsig:.3e}; improvement={sig/oldsig:.1f}x")

    # C4 A^2 scaling with A=2 same three fine N
    G2 = {}
    for N in (32, 48, 64, 96):
        Tn = 12 * N
        tn = np.arange(0, Tn + 1e-9, 0.005)
        Qn = evolve1(N, 2.0, T=Tn)
        zcn = crossings_cubic(tn, Qn)
        G2[N] = G_new(zcn, N, 2.0)[0]
    xs3b = np.array([xs[N] for N in (48, 64, 96)])
    ys3b = np.array([G2[N] for N in (48, 64, 96)])
    g02 = float(np.polyfit(xs3b, ys3b, 1)[1])
    relA = abs(g02 - g0) / abs(G0)
    report("C4 A2标度", relA < 5e-4,
           f"g0(A2)={g02:.8f} g0(A3)={g0:.8f} rel={relA:.2e} (thr 5e-4)")
    print(f"    diag A2: " + " ".join(f"N={N}:{G2[N]:.7f}" for N in (32, 48, 64, 96)))

    # old protocol replication of 2197 (diagnostic)
    print("    diag old-protocol A3: " + " ".join(f"N={N}:{G3old[N]:.7f}" for N in (32, 48, 64)))
    return G3, G3old, g0, g02


def make_figure(G3, G3old, d_spreads):
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    Ns = [16, 24, 32, 48, 64, 96]
    xx = [((2 * np.pi / N) ** 2, G3[N]) for N in Ns]
    ax[0].plot([p[0] for p in xx[4:]], [p[1] for p in xx[4:]], "o-", color="#1f5fa8", label="A=3 initial-phase locked")
    ax[0].plot([(2*np.pi/N)**2 for N in (16,24,32,48,64)], [G3old[N] for N in (16,24,32,48,64)], "s--", color="#aa3333", label="old 4-crossing")
    ax[0].axhline(G0, color="k", lw=0.9, ls=":", label="-3/64")
    ax[0].set_xlabel(r"$x=(2\pi/N)^2$")
    ax[0].set_ylabel("G")
    ax[0].set_title("A=3: G_N and extrapolation")
    ax[0].legend(fontsize=8)

    # right: half-period sequence for A=3 N=32
    N = 32
    Tn = 12 * N
    tn = np.arange(0, Tn + 1e-9, 0.005)
    Qn = evolve1(N, 3.0, T=Tn)
    zcn = crossings_cubic(tn, Qn)
    gaps = np.diff(zcn)[:20]
    ax[1].plot(np.arange(len(gaps)), gaps, "o-", color="#1f5fa8", ms=4)
    T0 = float(np.polyval(np.polyfit(np.arange(12), gaps[:12], 3), 0.0))
    ax[1].axhline(T0, color="#2a7f2a", ls="--", label=f"extrap T0={T0:.5f}")
    ax[1].set_xlabel("k (half-period index)")
    ax[1].set_ylabel("T_k = t_{k+1}-t_k")
    ax[1].set_title("A=3 N=32 slow drift and initial extrapolation")
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(IMG, dpi=150)
    print(f"saved figure: {IMG}")


if __name__ == "__main__":
    print("=" * 72)
    print("p2199: A=3 lattice convergence with initial-phase locked extrapolation")
    print("=" * 72)
    d_spreads, _ = run_s()
    G3, G3old, g0, g02 = run_c(d_spreads)
    make_figure(G3, G3old, d_spreads)
    print("-" * 72)
    print(f"summary: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        raise SystemExit(1)
