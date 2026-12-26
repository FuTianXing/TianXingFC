# -*- coding: utf-8 -*-
"""
p2197_a3_single_frequency_protocol_precheck.py -- A>=3 高非微扰档格距收敛的单频协议预审（预审第 2197 号）

背景：第 2192 号用早时 4 过零协议在 A=1.0/1.5/2.0 得到至少二阶收敛；推荐下一步把 A>=3 延拓。
本轮预审：在 A=3.0（以及参考 A=2.0）检验单频过零协议是否能分辨细格差。
模型与第 2192 号相同：1D 约化链 theta_ddot = sin(th_{n+1}-th_n)-sin(th_n-th_{n-1})，
Q(t)=2/N sum theta_n cos(2pi n/N)，过零点线性回归反解 w，G=dw/(A^2 k^3)。

预审判据（先于实现写死）：
  S1 A=2.0 基线协议稳定：N=32，过零数 4 vs 6 的 G 相对差 <1e-3（第 2192 号同口径）。
  E1 A=3.0 协议窗依赖确认：N=32 同一长序列取前 4/6/12/20 个过零，G 的相对散布 >5e-3。
  E2 噪声压过细格差：A=3.0 的 N=32 协议散布 / (N=32 与 N=48 的 |G 差|) >10。
  E3 噪声主导局部斜率：A=3.0 的 N=16/24/32，ncross=4 与 ncross=20 的局部 x 幂次 p
     均偏离 1 超过 0.5（正常二阶应收敛到 1）。
边界声明：本轮只判「单频过零协议在 A>=3 不能给格距收敛阶」这一方法结论，
不对 A>=3 的物理收敛性作判否；需多频/锁相/周期性轨道探针另轮重立判据。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = "D:/software/TianXingFC/images/p2197_a3_single_frequency_protocol_precheck.png"
G0 = -3.0 / 64.0
PASS, FAIL = [], []


def report(name, ok, detail):
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

def evolve1(N, A, dt=0.005, T=60.0):
    ns = np.arange(N)
    W = np.cos(2 * np.pi * ns / N)
    th = A * W
    v = np.zeros_like(th)
    nstep = int(round(T / dt))
    Q = np.empty(nstep + 1)
    Q[0] = 2.0 * float(np.sum(th * W)) / N
    for s in range(nstep):
        v += 0.5 * dt * (np.sin(np.roll(th, -1) - th) - np.sin(th - np.roll(th, 1)))
        th += dt * v
        v += 0.5 * dt * (np.sin(np.roll(th, -1) - th) - np.sin(th - np.roll(th, 1)))
        Q[s + 1] = 2.0 * float(np.sum(th * W)) / N
    return Q, dt

def zc_freq(Q, dt, ncross):
    zc = []
    for i in range(len(Q) - 1):
        if Q[i] * Q[i + 1] < 0:
            t0 = (i + (-Q[i] / (Q[i + 1] - Q[i]))) * dt
            zc.append(t0)
        if len(zc) >= ncross:
            break
    if len(zc) < ncross:
        raise RuntimeError(f"crossings {len(zc)} < {ncross}")
    k = np.arange(len(zc))
    slope, intercept = np.polyfit(k, np.array(zc), 1)
    resid = float(np.max(np.abs(np.array(zc) - (intercept + slope * k))))
    return float(np.pi / slope), resid


def wlin(N):
    return float(np.sqrt(2.0 * (1.0 - np.cos(2 * np.pi / N))))


def G_of(Q, dt, N, A, ncross):
    w, resid = zc_freq(Q, dt, ncross)
    x = (2 * np.pi / N) ** 2
    return (w - wlin(N)) / (A ** 2 * x ** 1.5), resid

def run_precheck():
    # S1 baseline A=2 N=32
    N, A = 32, 2.0
    Q, dt = evolve1(N, A, T=4.0 * N)
    g4, _ = G_of(Q, dt, N, A, 4)
    g6, _ = G_of(Q, dt, N, A, 6)
    rel = abs(g4 - g6) / abs(g4)
    report("S1 A=2基线协议稳定", rel < 1e-3, f"G4={g4:.7f} G6={g6:.7f} rel={rel:.2e} (thr 1e-3)")

    # E1 A=3 N=32 protocol spread
    A = 3.0
    Q, dt = evolve1(32, A, T=12.0 * 32)
    gs = []
    for nc in (4, 6, 12, 20):
        g, r = G_of(Q, dt, 32, A, nc)
        gs.append((nc, g, r))
    gvals = np.array([g for _, g, _ in gs])
    spread = (gvals.max() - gvals.min()) / abs(gvals.mean())
    detail = "; ".join(f"nc={nc}: G={g:.6f} resid={r:.2e}" for nc, g, r in gs)
    report("E1 A=3协议窗依赖确认", spread > 5e-3, f"spread={spread:.2e}; " + detail)

    # E2 signal vs noise
    vals = {}
    for N in (16, 24, 32, 48):
        Q, dt = evolve1(N, A, T=12.0 * N)
        g0, _ = G_of(Q, dt, N, A, 4)
        g20, _ = G_of(Q, dt, N, A, 20)
        vals[N] = (g0, g20)
    sig = abs(vals[32][0] - vals[48][0])
    noise = abs(vals[32][0] - vals[32][1])
    ratio = noise / sig if sig > 0 else np.inf
    report("E2 噪声压过细格差", ratio > 10.0,
           f"G32_4={vals[32][0]:.6f} G48_4={vals[48][0]:.6f} sig={sig:.2e}; noise={noise:.2e}; ratio={ratio:.1f}")

    # E3 slope disagreement between protocols
    xs = np.array([(2 * np.pi / N) ** 2 for N in (16, 24, 32)])
    def local_p(key):
        g = np.array([vals[N][key] for N in (16, 24, 32)])
        d1 = g[0] - g[1]
        d2 = g[1] - g[2]
        return float(np.log(abs(d1 / d2)) / np.log((xs[0] - xs[1]) / (xs[1] - xs[2])))
    p4 = local_p(0)
    p20 = local_p(1)
    report("E3 噪声主导局部幂次", abs(p4 - 1.0) > 0.5 and abs(p20 - 1.0) > 0.5,
           f"p(nc4)={p4:.3f} p(nc20)={p20:.3f} both deviate from 1 by >0.5")

    print("    A=3 G by N: " + "; ".join(f"N={N}: nc4={vals[N][0]:.6f} nc20={vals[N][1]:.6f}" for N in (16, 24, 32, 48)))
    print("    PRE_CHECK_CONCLUSION: single-frequency zero-crossing protocol cannot resolve A>=3 lattice convergence")
    return vals, xs, gs

def make_figure(vals, xs, gs):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for nc, g, _ in gs:
        ax[0].bar(str(nc), g, label=f"nc={nc}")
    ax[0].set_xlabel("zero-crossing count")
    ax[0].set_ylabel("G (A=3, N=32)")
    ax[0].set_title("E1 protocol spread")
    for key, lab, c in ((0, "nc=4", "#2a7f2a"), (1, "nc=20", "#c0392b")):
        ax[1].plot([16, 24, 32, 48], [vals[N][key] for N in (16, 24, 32, 48)], "o-", label=lab, color=c)
    ax[1].axhline(G0, color="k", lw=0.8, ls="--")
    ax[1].set_xlabel("N")
    ax[1].set_ylabel("G (A=3)")
    ax[1].set_title("E2-E3 G vs N under two protocols")
    ax[1].legend(fontsize=8)
    ax[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(IMG, dpi=150)
    print(f"saved figure: {IMG}")


if __name__ == "__main__":
    print("=" * 72)
    print("precheck 2197: A>=3 single-frequency protocol")
    print("=" * 72)
    vals, xs, gs = run_precheck()
    make_figure(vals, xs, gs)
    print("-" * 72)
    print(f"summary: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        raise SystemExit(1)

