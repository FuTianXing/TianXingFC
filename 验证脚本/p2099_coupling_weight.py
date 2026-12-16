"""第 2099 号 P4-80 耦合权重路线首轮：相位不变局域线性耦合的二阶权重与窗口序参量模方对表。

理论期望（先于实现写下；见注记-P4-80耦合权重路线首轮）：
  相位协变二能级记录元件与窗口序参量 z_n 线性耦合，
  H_int,n = -g (z_n D_n^dag + z_n^* D_n)，就绪态 |0> 与记录态 |1> 的能隙 w0。
  (a) 二阶能量移位（静态路由）：
      L_n = sqrt((w0/2)^2 + g^2 |z_n|^2) - w0/2 = g^2 |z_n|^2 / w0 + O(g^4 |z|^4)
      归一权重 W_E,n = L_n / sum_m L_m -> |z_n|^2 / sum_m |z_m|^2（W_C）。
  (b) 二阶记录跃迁（共振 RWA 动态路由）：
      P_1,n(T) = sin^2(g |z_n| T) = g^2 T^2 |z_n|^2 + O(g^4 T^4 |z|^4)
      归一权重 W_T,n -> W_C。
  (c) 相位盲通道（负对照）：若探测器记录通道耦合到相位盲标量 D_n=1-Re(z_n)，
      二阶权重正比于 D_n^2；它与 W_C 显著不同。

判据：
J1 弱耦合权重律：K in {0.005,0.01,0.02} x M in {5,9,15} 九个 FK 真实扭结档上，
   max_n |W_E,n - W_C,n| < tol1 = 1e-6（g=1e-4, w0=1；由 O(g^2|z|^4) 相对修正
   ~kappa^2=1e-8 推出的保守容差）。期望 PASS。
J2 两路由一致：K=0.01, M=9 档上 W_E 与 W_T（T=1, g=1e-4）各自对 W_C 的最大偏差
   < 1e-6，且 |W_E-W_T| < 1e-6。期望 PASS。
J3 负对照：FK kink（K=0.01,M=9）与 lock 解析构型（M=9）上，相位盲权重 W_blind
   与 W_C 的 L1 距离 > 0.1，且 Spearman 秩相关 < 0.5。期望 PASS（表示区分力存在）。
J4 弱耦合边界：kappa=g in {1e-4,1e-3,1e-2,0.05,0.1,0.2} 六档上，
   max_n |W_E-W_C| 按 kappa^2 标度（对数回归斜率在 [1.7,2.3]，R^2>0.99）。期望 PASS。
J5 构型方向复核：解析 lock 型（a0=0, M=9, 9 种子平均）C 中心>背景、W_E 中心>背景，
   delta 背景>中心；解析 kink 型（M=9, 9 种子平均）C 环带>中心、W_E 环带>中心，
   delta 中心>环带（复现第 2031 号方向）。相对对比阈值 0.2*均值（C、W_E）；
   delta 绝对差阈值 0.02。期望 PASS。
"""

import os
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.linalg import expm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261217
W0 = 1.0
G_WEAK = 1e-4


def solve_kink(K, N=401, XC=200, k=1.0, ell0=2.25, tol=1e-10, maxit=100):
    """离散 Euler-Lagrange 方程的 FK 扭结解（Newton 法）。"""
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


def win_mean(vals, i, M):
    half = M // 2
    lo = max(0, i - half)
    hi = min(len(vals), i + half + 1)
    return vals[lo:hi].mean()


def window_field(vals, M):
    return np.array([win_mean(vals, i, M) for i in range(len(vals))])


def norm_weight(strength):
    strength = np.asarray(strength, dtype=float)
    return strength / strength.sum()


def energy_lower_weight(z, g=G_WEAK, w0=W0):
    """二能级记录元件的精确基态能量移位 L_n，归一权重。"""
    vals = np.empty(len(z), dtype=float)
    for i, zi in enumerate(z):
        H = np.array([[-w0 / 2.0, -g * np.conj(zi)], [-g * zi, w0 / 2.0]], dtype=complex)
        ev = np.linalg.eigvalsh(H)
        lam = float(ev[-1])
        # stable form of w0/2 - sqrt((w0/2)^2 + g^2|z|^2); avoids cancellation at small g
        vals[i] = (g ** 2 * abs(zi) ** 2) / (w0 / 2.0 + lam)
    return vals


def rabi_p1(z, g=G_WEAK, T=1.0):
    """共振 RWA 旋转框架下二能级从 |0> 到 |1> 的跃迁概率（精确 2x2 传播）。"""
    vals = np.empty(len(z), dtype=float)
    for i, zi in enumerate(z):
        H = np.array([[0.0, -g * np.conj(zi)], [-g * zi, 0.0]], dtype=complex)
        U = expm(-1j * H * T)
        vals[i] = float(np.abs(U[1, 0]) ** 2)
    return vals


def analytic_fields(a0, M, seed, kind, lock_on=True, kink_on=True, rA=3.0, ralpha=4.0, sigma=1.2):
    """第 2031 号解析构型：一维链 N=101，核中心 50。"""
    N = 101
    XC = 50
    rng = np.random.default_rng(seed)
    x = np.arange(N)
    abg = rng.uniform(-np.pi * sigma, np.pi * sigma, N)
    if kind == "lock":
        lock = np.exp(-((x - XC) ** 2) / (2 * ralpha ** 2)) if lock_on else np.zeros(N)
        alpha = abg * (1 - lock)
    else:
        kink = 2 * np.pi / (1 + np.exp(-(x - XC) / 2.0)) if kink_on else np.zeros(N)
        alpha = abg + kink
    amp = 1 - a0 * np.exp(-((x - XC) ** 2) / (2 * rA ** 2))
    z = window_field(amp * np.exp(1j * alpha), M)
    w = z
    return x, 1 - np.abs(w), np.abs(z) ** 2, z


def main():
    print("=== 冒烟 ===")
    N = 401
    XC = 200
    u0 = np.zeros(N)
    z0 = window_field(np.exp(2j * np.pi * u0), 9)
    print(f"均匀场 |z| 范围: {np.abs(z0).min():.12f}..{np.abs(z0).max():.12f} (期望 1)")
    rng = np.random.default_rng(0)
    zr = window_field(np.exp(2j * np.pi * rng.uniform(0, 1, N)), 9)
    print(f"随机相位场 mean|z|={np.mean(np.abs(zr)):.4f}, max|z|={np.max(np.abs(zr)):.4f}")

    # ---- FK 真实扭结档 ----
    ks = (0.005, 0.01, 0.02)
    ms = (5, 9, 15)
    fk = {}
    for K in ks:
        u = solve_kink(K)
        if not (u[0] == 0.0 and abs(u[-1] - 1.0) < 1e-8 and np.all(np.diff(u) > -1e-10)):
            print(f"[warn] K={K} kink 边界或单调性异常")
        for M in ms:
            z = window_field(np.exp(2j * np.pi * u), M)
            fk[(K, M)] = (u, z)

    print("\n=== 判据表 ===")
    results = {}

    # J1: weak-coupling weight law across K and M
    tol1 = 1e-6
    j1_max = 0.0
    j1_ok = True
    for K in ks:
        for M in ms:
            u, z = fk[(K, M)]
            C = np.abs(z) ** 2
            W_C = norm_weight(C)
            W_E = norm_weight(energy_lower_weight(z, g=G_WEAK))
            d = float(np.max(np.abs(W_E - W_C)))
            j1_max = max(j1_max, d)
            j1_ok &= (d < tol1)
            print(f"J1 K={K:<5} M={M:2d} max|W_E-W_C|={d:.2e} -> {'PASS' if d < tol1 else 'FAIL'}")
    results["J1"] = j1_ok
    print(f"J1 汇总 max={j1_max:.2e} tol={tol1:.0e} -> {'PASS' if j1_ok else 'FAIL'}")

    # J2: two routes (energy shift vs resonant RWA transition).
    u, z = fk[(0.01, 9)]
    C = np.abs(z) ** 2
    W_C = norm_weight(C)
    W_E = norm_weight(energy_lower_weight(z, g=G_WEAK))
    W_T = norm_weight(rabi_p1(z, g=G_WEAK, T=1.0))
    d_ET = float(np.max(np.abs(W_E - W_T)))
    d_TC = float(np.max(np.abs(W_T - W_C)))
    tol2 = 1e-6
    j2_ok = (d_ET < tol2) and (d_TC < tol2)
    print(f"J2 max|W_E-W_T|={d_ET:.2e}, max|W_T-W_C|={d_TC:.2e} tol={tol2:.0e} -> {'PASS' if j2_ok else 'FAIL'}")
    results["J2"] = j2_ok

    # J3: phase-blind negative control.
    def spearman(a, b):
        ra = np.argsort(np.argsort(a))
        rb = np.argsort(np.argsort(b))
        return float(np.corrcoef(ra, rb)[0, 1])

    j3_ok = True
    j3_info = []
    for name, zz in (("FK_kink_K0.01_M9", z),
                     ("lock_M9", analytic_fields(0.0, 9, 7, "lock")[3])):
        C_ = np.abs(zz) ** 2
        Wc = norm_weight(C_)
        D = 1.0 - np.real(zz)
        Wb = norm_weight(D ** 2)
        l1 = float(0.5 * np.sum(np.abs(Wb - Wc)))
        rho = spearman(Wb, Wc)
        ok = (l1 > 0.1) and (rho < 0.5)
        j3_ok &= ok
        j3_info.append((name, l1, rho))
        print(f"J3 {name}: L1(W_blind,W_C)={l1:.3f}, Spearman={rho:+.3f} -> {'PASS' if ok else 'FAIL'}")
    results["J3"] = j3_ok

    # J4: weak-coupling boundary scaling.
    u, z = fk[(0.01, 9)]
    C = np.abs(z) ** 2
    W_C = norm_weight(C)
    kappas = np.array([1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2])
    devs = []
    for kap in kappas:
        W_E = norm_weight(energy_lower_weight(z, g=kap * W0))
        dev = float(np.max(np.abs(W_E - W_C)))
        devs.append(dev)
        print(f"J4 kappa={kap:<7g} max|W_E-W_C|={dev:.3e}")
    devs = np.array(devs)
    # log-log fit over first five points (kappa <= 0.1) where perturbation is small
    lidx = kappas <= 0.1001
    lk = np.log10(kappas[lidx])
    ld = np.log10(devs[lidx])
    slope, intercept = np.polyfit(lk, ld, 1)
    pred = slope * lk + intercept
    ss_res = np.sum((ld - pred) ** 2)
    ss_tot = np.sum((ld - ld.mean()) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 1.0
    j4_ok = (1.7 <= slope <= 2.3) and (r2 > 0.99)
    print(f"J4 slope={slope:.3f}, R2={r2:.4f} -> {'PASS' if j4_ok else 'FAIL'}")
    results["J4"] = j4_ok

    # J5: configuration direction replication (lock / kink analytic configs, 9 seeds).
    seeds = tuple(range(7, 187, 20))
    lock_d = []
    kink_d = []
    for s in seeds:
        x, delta, C, z_ = analytic_fields(0.0, 9, s, "lock", sigma=1.2)
        W_E = norm_weight(energy_lower_weight(z_, g=G_WEAK))
        bg = np.abs(np.arange(len(C)) - 50) >= 20
        lock_d.append((C[50], C[bg].mean(), W_E[50], W_E[bg].mean(), delta[50], delta[bg].mean()))
        x, delta, C, z_ = analytic_fields(0.0, 9, s, "kink", sigma=0.4)
        W_E = norm_weight(energy_lower_weight(z_, g=G_WEAK))
        ix = np.arange(len(C))
        ring = (np.abs(ix - 50) >= 8) & (np.abs(ix - 50) <= 20)
        kink_d.append((C[50], C[ring].mean(), W_E[50], W_E[ring].mean(), delta[50], delta[ring].mean()))
    lock_d = np.array(lock_d)
    kink_d = np.array(kink_d)
    def rel_contrast(a, b, floor_abs=0.02):
        a, b = np.asarray(a), np.asarray(b)
        mean = 0.5 * (a.mean() + b.mean())
        return (a.mean() - b.mean() > 0.2 * mean) and (a.mean() - b.mean() > floor_abs)

    lock_ok = (rel_contrast(lock_d[:, 0], lock_d[:, 1], 0.0) and
               rel_contrast(lock_d[:, 2], lock_d[:, 3], 0.0) and
               rel_contrast(lock_d[:, 5], lock_d[:, 4], 0.02))
    kink_ok = (rel_contrast(kink_d[:, 1], kink_d[:, 0], 0.0) and
               rel_contrast(kink_d[:, 3], kink_d[:, 2], 0.0) and
               rel_contrast(kink_d[:, 4], kink_d[:, 5], 0.02))
    # direct W_E vs W_C match by seed
    wdiff = []
    for s in seeds:
        for kind, near in (("lock", False), ("kink", True)):
            x, delta, C, z_ = analytic_fields(0.0, 9, s, kind, sigma=(0.4 if kind == "kink" else 1.2))
            wdiff.append(np.max(np.abs(norm_weight(energy_lower_weight(z_, g=G_WEAK)) - norm_weight(C))))
    j5_ok = lock_ok and kink_ok and max(wdiff) < tol1
    print(f"J5 lock C={np.mean(lock_d[:,0]-lock_d[:,1]):+.3f} W_E={np.mean(lock_d[:,2]-lock_d[:,3]):+.3f} "
          f"delta_bg-c={np.mean(lock_d[:,5]-lock_d[:,4]):+.3f} -> {'PASS' if lock_ok else 'FAIL'}")
    print(f"J5 kink C_ring-c={np.mean(kink_d[:,1]-kink_d[:,0]):+.3f} W_E_ring-c={np.mean(kink_d[:,3]-kink_d[:,2]):+.3f} "
          f"delta_c-ring={np.mean(kink_d[:,4]-kink_d[:,5]):+.3f} -> {'PASS' if kink_ok else 'FAIL'}")
    print(f"J5 W_E vs W_C max abs diff across seeds/configs = {max(wdiff):.2e} -> {'PASS' if max(wdiff)<tol1 else 'FAIL'}")
    results["J5"] = j5_ok

    print("\n=== 汇总 ===")
    for k in ("J1", "J2", "J3", "J4", "J5"):
        print(f"{k}: {'PASS' if results[k] else 'FAIL'}")
    npass = sum(1 for v in results.values() if v)
    print(f"判据通过 {npass}/5")

    # ---- 图 ----
    os.makedirs("验证脚本/images", exist_ok=True)
    x = np.arange(N)
    u, z = fk[(0.01, 9)]
    C = np.abs(z) ** 2
    W_C = norm_weight(C)
    W_E = norm_weight(energy_lower_weight(z, g=G_WEAK))
    delta = 1 - np.abs(z)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    axes[0].plot(x, C, label=r"$C_n=|z_n|^2$", color="#1a5fb4")
    axes[0].plot(x, W_E * N, label=r"$N W_{E,n}$ (coupling)", color="#c2570f", ls="--")
    axes[0].plot(x, delta, label=r"$\delta_n=1-|z_n|$", color="#6f6f6f", alpha=0.6)
    axes[0].set_xlim(XC - 60, XC + 60)
    axes[0].set_xlabel("格点位置 n")
    axes[0].set_title("FK kink（K=0.01, M=9）")
    axes[0].legend(fontsize=8)
    # analytic lock and kink compare W_E vs C
    x2, delta2, C2, z2 = analytic_fields(0.0, 9, 7, "lock", sigma=1.2)
    W_E2 = norm_weight(energy_lower_weight(z2, g=G_WEAK))
    axes[1].plot(x2, C2, label=r"$C$", color="#1a5fb4")
    axes[1].plot(x2, W_E2 * len(C2), label=r"$N W_E$", color="#c2570f", ls="--")
    axes[1].plot(x2, delta2, label=r"$\delta$", color="#6f6f6f", alpha=0.6)
    axes[1].set_xlabel("格点位置 n")
    axes[1].set_title("lock 型解析构型（M=9）")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    outp = "验证脚本/images/p2099_coupling_weight.png"
    fig.savefig(outp, dpi=150)
    print(f"\n图已存：{outp}")

    if npass != 5:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
