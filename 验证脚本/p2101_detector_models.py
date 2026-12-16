# -*- coding: utf-8 -*-
r"""第 2101 号 P4-6 实现层首轮：过阻尼键变量与谐振模探测器模型的权重律与二阶谐次。

理论期望（先于实现写下；见注记-P4-6实现层首轮）：
  场窗口序参量及其 k 次谐次：
      z_n^{(k)} = (1/M) sum_{m in win(n)} exp(i k alpha_m),  z_n=z_n^{(1)}.
  权重取归一响应降低：W_n = L_n / sum_m L_m，L_n = -Delta F_n（过阻尼）或 -E_0,n（谐振模）。
  两模型均须在弱耦合/静态源极限下给出 W_C,n = |z_n|^2 / sum_m |z_m|^2.

  模型 O（过阻尼键相位变量）：
    每层单位模键相位 beta_n，过阻尼朗之万 gamma beta_dot = -dU/dbeta + xi，
    <xi(t)xi(t')> = 2 gamma T delta(t-t')；定态 Gibbs。
    U_n(beta) = -M sum_k J_k |z_n^{(k)}| cos(k beta - arg z_n^{(k)}).
    (a) 仅 k=1，x_n = J_1 M |z_n| / T = kappa |z_n|：
        Z_n = I_0(x_n),  Delta F_n = -T ln I_0(x_n)
        => W_n^{(O)} = W_C,n [1 + O(kappa^2)]，弱耦合误差按 kappa^2 标度。
    (b) 强耦合 x>>1：ln I_0(x) ~ x => W_n^{(O)} -> W_abs,n = |z_n|/sum_m |z_m|。
    (c) k=1,2 同时存在（r=J_2/J_1）：
        ln Z_n = (kappa^2/4)(|z_1|^2 + r^2 |z_2|^2)
                 + (kappa^3 r/8) |z_1|^2 |z_2| cos(2 phi_1 - phi_2) + O(kappa^4).
        纯 k=2 探测器给出 W_2,n = |z_n^{(2)}|^2 / sum_m |z_m^{(2)}|^2，与 W_C 显著不同。

  模型 H（谐振模探测器）：
    每层玻色模 a_n，H_0 = omega_0 a_n^dag a_n，场取固定构型作经典源。
    (a) 基频 U(1) 协变耦合 H_int,n = -g_1 (a_n^dag z_n + a_n z_n^*):
        配方给出精确位移振子基态降低 L_n = g_1^2 |z_n|^2 / omega_0（对任意 g_1 精确），
        故 W_n^{(H)} = W_C,n，无弱耦合修正。
    (b) 二次谐次耦合（探测器二次响应）
        H_int,n = -g_2 (a_n^{dag 2} z_n^{(2)} + a_n^2 z_n^{(2)*});
        二阶微扰：E_n = -(g_1^2 |z_1|^2 + g_2^2 |z_2|^2)/omega_0 + O(g^4).
        权重污染首项为 (g_2/g_1)^2 |z_2|^2 归一分。

判据（先于运行锁定）：
  O1 弱耦合权重律：lock/kink（N=101, M=9, seed=7, sigma=1.2）与九档 FK 扭结上，
     kappa=0.01 单谐次：max_config L1(W_O,W_C) < tol_O1=5e-6。
  O2 二阶标度：lock/kink 上 kappa in {0.01,0.02,0.05,0.1}，L1(W_O,W_C) 对 kappa 的对数
     斜率在 [1.9,2.1]，R^2>0.999。
  O3 二阶谐次与相位交叉：
     3a lock/kink, kappa=0.005, r in {0.1,0.3,0.5}：L1(W_O,W_p) < 2e-4，
        W_p ∝ |z_1|^2 + r^2 |z_2|^2；
     3b kappa=0.005, r=0.5：ln Z - 二阶主项 与 (kappa^3 r/8)|z_1|^2|z_2|cos(2phi1-phi2)
        的最大残差 < 0.01 * 最大主修正量；
     3c 纯二次谐次权重 W_2 与 W_C 的 L1 > 0.4（lock 与 kink）。
  O4 强耦合跨界：lock/kink 上 kappa in {0.01,0.1,0.3,1,3,10,30}：
     kappa=0.01 时 L1(W_O,W_C)<1e-6（已含于 O1）；kappa=30 时
     L1(W_O,W_abs)<0.05 且 L1(W_O,W_C)>0.10；L1_C 单调增、L1_abs 单调减。
  H1 谐振模基频精确：lock/kink 上 k1 in {1e-3,1e-2,0.1}，Fock 截断 16 维精确对角化：
     L1(W_H,W_C)<1e-8；能量降低相对解析式 g1^2|z1|^2/omega0 的最大偏差 < 1e-5；
     16 维与 24 维截断的权重 L1 差 < 1e-9。
  H2 谐振模二次谐次：
     2a lock/kink, k2=0.01 纯二次谐次：W_H 与 W_2 的 L1 < 2e-5，且 L1(W_2,W_C)>0.4；
     2b k1=0.002,k2=0.0002（r=0.1）：W_H 与 W_p 的 L1 < 1e-4；
     2c k1=0.01，r in {0,0.1,0.3,0.5}：L1(W_H,W_C) 随 r 严格递增，r=0.5 时 >0.05。

数值实现：模型 O 用 256 点周期梯形积分（解析周期函数，精度远优于阈值）；
模型 H 用 scipy.linalg.eigh 对截断 Fock 矩阵取基态。无随机蒙特卡洛。
"""

import os
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.linalg import eigh
from scipy.special import i0
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

BETA_GRID = np.linspace(0.0, 2 * np.pi, 256, endpoint=False)


def win_mean(vals, i, M):
    half = M // 2
    lo = max(0, i - half)
    hi = min(len(vals), i + half + 1)
    return vals[lo:hi].mean()


def window_field(vals, M):
    return np.array([win_mean(vals, i, M) for i in range(len(vals))])


def solve_kink(K, N=401, XC=200, k=1.0, ell0=2.25, tol=1e-10, maxit=100):
    i = np.arange(N)
    u = (2 / np.pi) * np.arctan(np.exp((i - XC) / ell0))
    u[0], u[-1] = 0.0, 1.0
    for _ in range(maxit):
        F = k * (u[2:] - 2 * u[1:-1] + u[:-2]) - 2 * np.pi * K * np.sin(2 * np.pi * u[1:-1])
        diag = -2 * k - (2 * np.pi) ** 2 * K * np.cos(2 * np.pi * u[1:-1])
        n = N - 2
        A = diags([np.full(n - 1, k), diag, np.full(n - 1, k)], [-1, 0, 1], format="csc")
        du = spsolve(A, -F)
        u[1:-1] += du
        if np.max(np.abs(F)) < tol:
            break
    return u


def analytic_config(kind, M=9, seed=7, sigma=1.2, ralpha=4.0):
    N = 101
    XC = 50
    rng = np.random.default_rng(seed)
    x = np.arange(N)
    abg = rng.uniform(-np.pi * sigma, np.pi * sigma, N)
    if kind == "lock":
        lock = np.exp(-((x - XC) ** 2) / (2 * ralpha ** 2))
        alpha = abg * (1 - lock)
    else:
        kink = 2 * np.pi / (1 + np.exp(-(x - XC) / 2.0))
        alpha = abg + kink
    psi = np.exp(1j * alpha)
    z1 = window_field(psi, M)
    z2 = window_field(psi ** 2, M)
    return alpha, z1, z2


def norm_weight(strength):
    strength = np.asarray(strength, dtype=float)
    return strength / strength.sum()


def l1(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(0.5 * np.sum(np.abs(a / a.sum() - b / b.sum())))


def logmeanexp(exponent):
    m = np.max(exponent)
    return float(m + np.log(np.mean(np.exp(exponent - m))))


def overdamped_logz(z1, z2=None, kappa=0.01, r=0.0):
    """模型 O：无量纲 -Delta F / T = ln Z_n，逐层计算。"""
    a1 = np.abs(z1)
    p1 = np.angle(z1)
    if z2 is None:
        return np.log(i0(kappa * a1))
    a2 = np.abs(z2)
    p2 = np.angle(z2)
    vals = []
    for A, B, ph1, ph2 in zip(a1, a2, p1, p2):
        exponent = kappa * A * np.cos(BETA_GRID) + kappa * r * B * np.cos(
            2 * BETA_GRID - ph2 + 2 * ph1
        )
        vals.append(logmeanexp(exponent))
    return np.array(vals)


def fock_ops(nmax):
    a = np.zeros((nmax, nmax), dtype=complex)
    for i in range(nmax - 1):
        a[i, i + 1] = np.sqrt(i + 1.0)
    adag = a.conj().T
    return a, adag


def harmonic_ground_lowering(z1, z2, k1, k2, omega0=1.0, nmax=16):
    """模型 H：截断 Fock 空间精确基态能量降低 -E0（逐层）。"""
    n = np.arange(nmax)
    a, adag = fock_ops(nmax)
    a2 = a @ a
    a2d = adag @ adag
    out = []
    for z_1, z_2 in zip(z1, z2):
        H = np.diag(n.astype(float)) * omega0
        if k1 != 0.0:
            H = H - k1 * (adag * z_1 + a * np.conj(z_1))
        if k2 != 0.0:
            H = H - k2 * (a2d * z_2 + a2 * np.conj(z_2))
        ev = eigh(H, eigvals_only=True, subset_by_index=[0, 0])[0]
        out.append(float(-ev))
    return np.array(out)


def harmonic_weights(z1, z2, k1, k2, nmax=16):
    return norm_weight(harmonic_ground_lowering(z1, z2, k1, k2, nmax=nmax))


def fit_log_slope(x, y):
    lx = np.log10(np.asarray(x, dtype=float))
    ly = np.log10(np.asarray(y, dtype=float))
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return float(slope), float(r2)


def main():
    cfg = {}
    for kind in ("lock", "kink"):
        _, z1, z2 = analytic_config(kind)
        cfg[kind] = (z1, z2)

    fk = {}
    for K in (0.005, 0.01, 0.02):
        u = solve_kink(K)
        psi = np.exp(2j * np.pi * u)
        for M in (5, 9, 15):
            z1 = window_field(psi, M)
            z2 = window_field(psi ** 2, M)
            fk[(K, M)] = (z1, z2)

    results = {}

    print("=== O1 过阻尼键变量弱耦合权重律 ===")
    o1_ok = True
    o1_max = 0.0
    for name, (z1, z2) in list(cfg.items()) + [(f"FK K={K},M={M}", v) for (K, M), v in fk.items()]:
        a1 = np.abs(z1)
        Wc = norm_weight(a1 ** 2)
        logz = overdamped_logz(z1, kappa=0.01)
        Wo = norm_weight(logz)
        d = float(np.max(np.abs(Wo - Wc)))
        o1_max = max(o1_max, d)
        o1_ok &= d < 5e-6
        print(f"  {name:<14} max|W_O-W_C|={d:.3e}")
    print(f"O1 max={o1_max:.3e} tol=5e-6 -> {'PASS' if o1_ok else 'FAIL'}")
    results["O1"] = o1_ok

    print("\n=== O2 二阶标度 ===")
    o2_ok = True
    kap_scan = np.array([0.01, 0.02, 0.05, 0.1])
    for kind, (z1, z2) in cfg.items():
        a1 = np.abs(z1)
        Wc = norm_weight(a1 ** 2)
        l1s = []
        for kap in kap_scan:
            Wo = norm_weight(overdamped_logz(z1, kappa=kap))
            l1s.append(l1(Wo, Wc))
        slope, r2 = fit_log_slope(kap_scan, l1s)
        ok = (1.9 <= slope <= 2.1) and (r2 > 0.999)
        o2_ok &= ok
        print(f"  {kind}: L1={['%.3e' % v for v in l1s]} slope={slope:.4f} R2={r2:.6f}")
    print(f"O2 -> {'PASS' if o2_ok else 'FAIL'}")
    results["O2"] = o2_ok

    print("\n=== O3 二次谐次与相位交叉 ===")
    o3a_ok = True
    o3b_ok = True
    o3c_ok = True
    for kind, (z1, z2) in cfg.items():
        a1 = np.abs(z1)
        a2 = np.abs(z2)
        Wc = norm_weight(a1 ** 2)
        for r in (0.1, 0.3, 0.5):
            Wo = norm_weight(overdamped_logz(z1, z2, kappa=0.005, r=r))
            Wp = norm_weight(a1 ** 2 + r ** 2 * a2 ** 2)
            d = l1(Wo, Wp)
            o3a_ok &= d < 2e-4
            print(f"  O3a {kind} r={r}: L1(W_O,W_p)={d:.3e}")
        # phase-sensitive third-order term at r=0.5
        kap, r = 0.005, 0.5
        logz = overdamped_logz(z1, z2, kappa=kap, r=r)
        lead = (kap ** 2 / 4.0) * (a1 ** 2 + r ** 2 * a2 ** 2)
        diff = logz - lead
        A = kap * a1
        B = kap * r * a2
        pred = (A ** 2 * B) * np.cos(2 * np.angle(z1) - np.angle(z2)) / 8.0
        res = float(np.max(np.abs(diff - pred)))
        scale = float(np.max(np.abs(diff)))
        ok = res < 0.01 * scale
        o3b_ok &= ok
        print(f"  O3b {kind}: max|diff|={scale:.3e} max|diff-pred|={res:.3e} ratio={res/scale:.3e}")
        W2 = norm_weight(a2 ** 2)
        d2 = l1(W2, Wc)
        o3c_ok &= d2 > 0.4
        print(f"  O3c {kind}: L1(W_2,W_C)={d2:.4f}")
    print(f"O3 -> {'PASS' if (o3a_ok and o3b_ok and o3c_ok) else 'FAIL'}")
    results["O3"] = o3a_ok and o3b_ok and o3c_ok

    print("\n=== O4 强耦合跨界 ===")
    o4_ok = True
    kappas = [0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
    o4_data = {}
    for kind, (z1, z2) in cfg.items():
        a1 = np.abs(z1)
        Wc = norm_weight(a1 ** 2)
        Wa = norm_weight(a1)
        L1c = []
        L1a = []
        Ws = {}
        for kap in kappas:
            Wo = norm_weight(overdamped_logz(z1, kappa=kap))
            Ws[kap] = Wo
            L1c.append(l1(Wo, Wc))
            L1a.append(l1(Wo, Wa))
        mono_c = bool(np.all(np.diff(L1c) > 0))
        mono_a = bool(np.all(np.diff(L1a) < 0))
        ok = (L1c[0] < 1e-6 and L1a[-1] < 0.05 and L1c[-1] > 0.10 and mono_c and mono_a)
        o4_ok &= ok
        o4_data[kind] = (L1c, L1a, Ws, Wc, Wa)
        print(f"  {kind}: L1_C(end)={L1c[-1]:.4f} L1_abs(end)={L1a[-1]:.4f} mono=({mono_c},{mono_a})")
    print(f"O4 -> {'PASS' if o4_ok else 'FAIL'}")
    results["O4"] = o4_ok

    print("\n=== H1 谐振模基频精确 ===")
    h1_ok = True
    for kind, (z1, z2) in cfg.items():
        a1 = np.abs(z1)
        Wc = norm_weight(a1 ** 2)
        for k1 in (1e-3, 1e-2, 0.1):
            E = harmonic_ground_lowering(z1, z2, k1, 0.0, nmax=16)
            Wh = norm_weight(E)
            d = l1(Wh, Wc)
            rel = float(np.max(np.abs(E - k1 ** 2 * a1 ** 2) / (k1 ** 2 * a1 ** 2)))
            okt = d < 1e-8 and rel < 1e-5
            h1_ok &= okt
            print(f"  {kind} k1={k1:g}: L1(W_H,W_C)={d:.3e} maxrelE={rel:.3e}")
        E24 = harmonic_ground_lowering(z1, z2, 1e-2, 0.005, nmax=24)
        E16 = harmonic_ground_lowering(z1, z2, 1e-2, 0.005, nmax=16)
        dtr = l1(norm_weight(E16), norm_weight(E24))
        h1_ok &= dtr < 1e-9
        print(f"  {kind} truncation 16 vs 24: L1={dtr:.3e}")
    print(f"H1 -> {'PASS' if h1_ok else 'FAIL'}")
    results["H1"] = h1_ok

    print("\n=== H2 谐振模二次谐次 ===")
    h2a_ok = True
    h2b_ok = True
    h2c_ok = True
    h2_data = {}
    for kind, (z1, z2) in cfg.items():
        a1 = np.abs(z1)
        a2 = np.abs(z2)
        Wc = norm_weight(a1 ** 2)
        W2 = norm_weight(a2 ** 2)
        Wh2 = harmonic_weights(z1, z2, 0.0, 0.01, nmax=16)
        d2 = l1(Wh2, W2)
        d2c = l1(W2, Wc)
        h2a_ok &= (d2 < 2e-5 and d2c > 0.4)
        print(f"  H2a {kind}: L1(W_H(k2 only),W_2)={d2:.3e} L1(W_2,W_C)={d2c:.4f}")
        Wh = harmonic_weights(z1, z2, 0.002, 0.0002, nmax=16)
        Wp = norm_weight(a1 ** 2 + 0.1 ** 2 * a2 ** 2)
        dab = l1(Wh, Wp)
        h2b_ok &= dab < 1e-4
        print(f"  H2b {kind}: L1(W_H,W_p)={dab:.3e}")
        rs = [0.0, 0.1, 0.3, 0.5]
        l1s = []
        for r in rs:
            Wh = harmonic_weights(z1, z2, 0.01, 0.01 * r, nmax=16)
            l1s.append(l1(Wh, Wc))
        mono = bool(np.all(np.diff(l1s) > 0))
        ok = mono and l1s[-1] > 0.05
        h2c_ok &= ok
        h2_data[kind] = (rs, l1s)
        print(f"  H2c {kind}: L1 vs r={['%.4f' % v for v in l1s]} mono={mono}")
    print(f"H2 -> {'PASS' if (h2a_ok and h2b_ok and h2c_ok) else 'FAIL'}")
    results["H2"] = h2a_ok and h2b_ok and h2c_ok

    print("\n=== 汇总 ===")
    for k in ("O1", "O2", "O3", "O4", "H1", "H2"):
        print(f"{k}: {'PASS' if results[k] else 'FAIL'}")
    npass = sum(1 for v in results.values() if v)
    print(f"判据通过 {npass}/6")

    # ---- figure ----
    os.makedirs("验证脚本/images", exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))
    z1, z2 = cfg["lock"]
    a1 = np.abs(z1)
    L1c, L1a, Ws, Wc, Wa = o4_data["lock"]
    ax = axes[0, 0]
    ax.plot(kappas, L1c, "o-", color="#1a5fb4", label=r"$L1(W_O,W_C)$")
    ax.plot(kappas, L1a, "s--", color="#c2570f", label=r"$L1(W_O,W_{\rm abs})$")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\kappa=J_1M/T$")
    ax.set_title("过阻尼键变量：强耦合跨界")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(a1, Wc, ".", ms=4, label=r"$W_C\propto|z|^2$", color="#1a5fb4")
    ax.plot(a1, Wa, ".", ms=4, label=r"$W_{\rm abs}\propto|z|$", color="#c2570f")
    ax.plot(a1, Ws[0.01], ".", ms=3, label=r"$W_O(\kappa=0.01)$", color="#2a7d4f")
    ax.plot(a1, Ws[30.0], ".", ms=3, label=r"$W_O(\kappa=30)$", color="#7a1fa2")
    ax.set_xlabel(r"$|z_n|$")
    ax.set_ylabel("归一权重")
    ax.set_title("lock 构型：弱/强耦合权重")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for kind, marker in (("lock", "o"), ("kink", "s")):
        rs, l1s = h2_data[kind]
        ax.plot(rs, l1s, marker + "-", label=f"H {kind}")
        z1k, z2k = cfg[kind]
        a1k, a2k = np.abs(z1k), np.abs(z2k)
        Wck = norm_weight(a1k ** 2)
        vals = [l1(norm_weight(overdamped_logz(z1k, z2k, kappa=0.005, r=r)), Wck) for r in (0.1, 0.3, 0.5)]
        ax.plot([0.1, 0.3, 0.5], vals, marker + "--", label=f"O {kind}")
    ax.set_xlabel(r"$r=J_2/J_1$（或 $g_2/g_1$）")
    ax.set_ylabel(r"$L1(W,W_C)$")
    ax.set_title("二次谐次污染随耦合比")
    ax.legend(fontsize=7, ncol=2)

    ax = axes[1, 1]
    W2 = norm_weight(np.abs(z2) ** 2)
    ax.plot(Wc, W2, "o", ms=4, color="#c2570f")
    ax.plot([0, max(Wc.max(), W2.max())], [0, max(Wc.max(), W2.max())], "k--", lw=1)
    ax.set_xlabel(r"$W_C$")
    ax.set_ylabel(r"$W_2\propto|z^{(2)}|^2$")
    ax.set_title("纯二次谐次探测器的偏离（lock）")
    fig.tight_layout()
    outp = "验证脚本/images/p2101_detector_models.png"
    fig.savefig(outp, dpi=150)
    print(f"图已存：{outp}")

    if npass != 6:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
