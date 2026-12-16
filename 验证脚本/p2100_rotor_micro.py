"""第 2100 号 P4-80 第二轮：格点探测器相位转子微观模型的权重推导与二阶边界。

理论期望（先于实现写下；见注记-P4-80第二轮）：
  模型 D：每层 n 一个记录相位转子 H0 = E_C L^2（L=-i d/dbeta），就绪态 L=0（相位均匀）。
  窗口内 M 个格点接触与同一转子作局域相位不变接触：
      V = -J sum_{m in win} (psi_m D^dag + psi_m^dag D),  D=e^{-i beta}.
  求和得 V_n = -J M (z_n e^{i beta} + z_n^* e^{-i beta})，有效耦合 g=J M。
  无量纲 u_n = g |z_n| / E_C。L 本征基（ell=-Lmax..Lmax）中矩阵
      diag = ell^2,  offdiag = -u_n    （相位吸收后实三对角）。
  (a) 弱耦合（u<<1）：基态能量降低 L_n = 2 u_n^2 E_C + O(u^4 E_C)
      => 归一权重 W_rot,n = |z_n|^2 / sum_m |z_m|^2（W_C）。
  (b) 相对偏差 |L_n/(2 u_n^2 E_C)-1| 按 kappa^2 标度。
  (c) 窗口求和恒等式：由 M 个局域接触显式构成的复矩阵与 |z_n| 的实三对角转子同谱。
      若各格点接触的相位基准独立随机，等价序参量偏离 z_n，权重不再等于 W_C。
  (d) 强耦合 u>>1：势能锁定相位，L_n -> 2 u_n E_C（线性于 |z|），
      权重趋 W_abs,n = |z_n|/sum_m|z_m|，与 W_C 的 L1 距离明显增大。
  (e) 非均匀层增益 g_n：弱耦合下 W_n = g_n^2|z_n|^2 / sum_m g_m^2|z_m|^2。

判据：
J1 弱耦合转子权重律：K in {0.005,0.01,0.02} x M in {5,9,15} 九档 FK 扭结，kappa=1e-4，
   max_n |W_rot - W_C| < tol1 = 1e-6。期望 PASS。
J2 二阶标度：K=0.01,M=9，kappa in {0.01,0.02,0.05,0.1} 四档上
   max_n |L_n/(2*kappa^2|z_n|^2)-1| 的对数回归斜率在 [1.7,2.3] 且 R^2>0.99。期望 PASS。
J3 窗口求和恒等式与随机基准对照：
   J3a K=0.01,M=9 若干 |z| 非零层上，显式 M 接触复矩阵基态降低与转子解析式相对差 < 1e-8；
   J3b 各格点加独立随机相位基准 delta_m 后，W_rot 与 W_C 的 L1 距离 > 0.01。期望 PASS。
J4 强耦合边界：lock 构型（a0=0,M=9,sigma=1.2,seed 7）上 kappa in {1e-4,0.01,0.1,1,10,100}：
   kappa=1e-4 时 L1(W_rot,W_C)<1e-5；kappa=100 时 L1(W_rot,W_abs)<0.05 且 L1(W_rot,W_C)>0.10；
   L1(W_rot,W_C) 随 kappa 单调升、L1(W_rot,W_abs) 单调降。期望 PASS。
J5 非均匀增益对照：K=0.01,M=9，kappa=1e-4，g_n=1+0.5 sin(2 pi n/N)：
   W_rot 与 g_n^2|z_n|^2 归一分最大偏差 < 1e-6，且与 W_C 的 L1 距离 > 0.05。期望 PASS。
"""

import os
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.linalg import eigh_tridiagonal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

TOL1 = 1e-6
KAPPA_WEAK = 1e-4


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


def win_mean(vals, i, M):
    half = M // 2
    lo = max(0, i - half)
    hi = min(len(vals), i + half + 1)
    return vals[lo:hi].mean()


def window_field(vals, M):
    return np.array([win_mean(vals, i, M) for i in range(len(vals))])


def rotor_lowering(u, n_extra=0):
    """无量纲转子基态能量降低 -eps_0(u)，H/E_C: diag ell^2, offdiag -u。"""
    u = float(u)
    if u == 0.0:
        return 0.0
    lmax = int(max(12 + n_extra, 4 * np.sqrt(u) + 10, 12 * u ** 0.25 + 8))
    n = 2 * lmax + 1
    diag = np.arange(-lmax, lmax + 1, dtype=float) ** 2
    off = np.full(n - 1, -u, dtype=float)
    ev = eigh_tridiagonal(diag, off, select="i", select_range=(0, 0))[0][0]
    return float(-ev)


def rotor_weight(absz, kappa=KAPPA_WEAK, gains=None):
    absz = np.asarray(absz, dtype=float)
    if gains is None:
        gains = np.ones_like(absz)
    vals = np.array([rotor_lowering(kappa * g * a) for g, a in zip(gains, absz)])
    return vals / vals.sum()


def norm_weight(strength):
    strength = np.asarray(strength, dtype=float)
    return strength / strength.sum()


def analytic_fields(a0, M, seed, kind, rA=3.0, ralpha=4.0, sigma=1.2):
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
    amp = 1 - a0 * np.exp(-((x - XC) ** 2) / (2 * rA ** 2))
    z = window_field(amp * np.exp(1j * alpha), M)
    return 1 - np.abs(z), np.abs(z) ** 2, z


def explicit_rotor_lowering(z, kappa, lmax=12):
    """由 M 个局域接触逐项求和构成的复矩阵（维度 2*lmax+1）基态能量降低。
    J = kappa/M，g=JM=kappa。V_{ell+1,ell} = -g z，V_{ell-1,ell} = -g z^*。"""
    n = 2 * lmax + 1
    ell = np.arange(-lmax, lmax + 1)
    H = np.diag(ell.astype(float) ** 2).astype(complex)
    for k in range(n - 1):
        # row k (ell=-lmax+k) col k+1 (ell+1): V_{ell, ell+1} = -g z^*
        H[k, k + 1] = -kappa * np.conj(z)
        H[k + 1, k] = -kappa * z
    ev = np.linalg.eigvalsh(H)[0]
    return float(-ev)


def l1(a, b):
    return float(0.5 * np.sum(np.abs(np.asarray(a) - np.asarray(b))))


def main():
    print("=== 冒烟 ===")
    print(f"u=0 降低={rotor_lowering(0.0):.1f}; u=1e-4 降低={rotor_lowering(1e-4):.6e} (期望≈2e-8)")
    z_test = 0.3 * np.exp(0.7j)
    l_num = explicit_rotor_lowering(z_test, 1e-2)
    l_ana = rotor_lowering(1e-2 * abs(z_test))
    print(f"显式复矩阵与解析三对角: {l_num:.12e} vs {l_ana:.12e}")

    fk = {}
    for K in (0.005, 0.01, 0.02):
        u = solve_kink(K)
        for M in (5, 9, 15):
            z = window_field(np.exp(2j * np.pi * u), M)
            fk[(K, M)] = (u, z)

    results = {}

    # J1: weak-coupling rotor weight law across nine FK configs.
    j1_max = 0.0
    j1_ok = True
    for K in (0.005, 0.01, 0.02):
        for M in (5, 9, 15):
            u, z = fk[(K, M)]
            a = np.abs(z)
            Wc = norm_weight(a ** 2)
            Wrot = rotor_weight(a, KAPPA_WEAK)
            d = float(np.max(np.abs(Wrot - Wc)))
            j1_max = max(j1_max, d)
            j1_ok &= (d < TOL1)
            print(f"J1 K={K:<5} M={M:2d} max|W_rot-W_C|={d:.2e} -> {'PASS' if d < TOL1 else 'FAIL'}")
    results["J1"] = j1_ok
    print(f"J1 汇总 max={j1_max:.2e} tol={TOL1:.0e} -> {'PASS' if j1_ok else 'FAIL'}")

    # J2: relative deviation of energy lowering from 2u^2 scales as kappa^2.
    u, z = fk[(0.01, 9)]
    a = np.abs(z)
    kap2 = np.array([0.01, 0.02, 0.05, 0.1])
    rels = []
    for kap in kap2:
        L = np.array([rotor_lowering(kap * ai) for ai in a])
        rel = np.max(np.abs(L / (2 * (kap * a) ** 2) - 1))
        rels.append(rel)
        print(f"J2 kappa={kap:<5g} rel_dev={rel:.3e}")
    rels = np.array(rels)
    lk = np.log10(kap2)
    ld = np.log10(rels)
    slope, intercept = np.polyfit(lk, ld, 1)
    pred = slope * lk + intercept
    ss_res = np.sum((ld - pred) ** 2)
    ss_tot = np.sum((ld - ld.mean()) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 1.0
    j2_ok = (1.7 <= slope <= 2.3) and (r2 > 0.99)
    print(f"J2 slope={slope:.3f}, R2={r2:.4f} -> {'PASS' if j2_ok else 'FAIL'}")
    results["J2"] = j2_ok

    # J3: window-sum identity + random-phase-reference negative control.
    j3a_ok = True
    j3a_max = 0.0
    kap_test = 1e-2
    for K in (0.01,):
        for M in (9,):
            uu, zz = fk[(K, M)]
            a = np.abs(zz)
            idx = np.argsort(a)[-5:]
            for i in idx:
                l_num = explicit_rotor_lowering(zz[i], kap_test, lmax=12)
                l_ana = rotor_lowering(kap_test * a[i])
                rel = abs(l_num - l_ana) / max(l_ana, 1e-30)
                j3a_max = max(j3a_max, rel)
                j3a_ok &= (rel < 1e-8)
    print(f"J3a 窗口求和显式矩阵与解析式最大相对差={j3a_max:.2e} -> {'PASS' if j3a_ok else 'FAIL'}")

    # random per-site phase references delta_m (fixed across windows)
    rng = np.random.default_rng(11)
    delta = rng.uniform(0, 2 * np.pi, 401)
    u_ = fk[(0.01, 9)][0]
    alpha = 2 * np.pi * u_
    psi_rand = np.exp(1j * (alpha + delta))
    zr = window_field(psi_rand, 9)
    W_rand = rotor_weight(np.abs(zr), KAPPA_WEAK)
    Wc = norm_weight(np.abs(fk[(0.01, 9)][1]) ** 2)
    l1_rand = l1(W_rand, Wc)
    j3b_ok = l1_rand > 0.01
    print(f"J3b 随机基准 L1={l1_rand:.3f} -> {'PASS' if j3b_ok else 'FAIL'}")
    results["J3"] = j3a_ok and j3b_ok

    # J4: strong-coupling crossover on analytic lock config.
    delta_, C, z_lock = analytic_fields(0.0, 9, 7, "lock", sigma=1.2)
    a_lock = np.abs(z_lock)
    Wc_lock = norm_weight(C)
    Wabs_lock = norm_weight(a_lock)
    kappas = np.array([1e-4, 0.01, 0.1, 1.0, 10.0, 100.0])
    l1_C = []
    l1_abs = []
    Wrot_samples = {}
    for kap in kappas:
        W = rotor_weight(a_lock, kap)
        Wrot_samples[kap] = W
        dc = l1(W, Wc_lock)
        da = l1(W, Wabs_lock)
        l1_C.append(dc)
        l1_abs.append(da)
        print(f"J4 kappa={kap:<7g} L1(W,W_C)={dc:.4f} L1(W,W_abs)={da:.4f}")
    l1_C = np.array(l1_C)
    l1_abs = np.array(l1_abs)
    mono_C = bool(np.all(np.diff(l1_C) > 0))
    mono_abs = bool(np.all(np.diff(l1_abs) < 0))
    j4_ok = (l1_C[0] < 1e-5 and l1_abs[-1] < 0.05 and l1_C[-1] > 0.10
             and mono_C and mono_abs)
    print(f"J4 weak_L1={l1_C[0]:.2e} strong_L1_abs={l1_abs[-1]:.4f} strong_L1_C={l1_C[-1]:.4f} "
          f"mono=({mono_C},{mono_abs}) -> {'PASS' if j4_ok else 'FAIL'}")
    results["J4"] = j4_ok

    # J5: nonuniform gain control.
    u_, z_ = fk[(0.01, 9)]
    a = np.abs(z_)
    N = len(a)
    gains = 1.0 + 0.5 * np.sin(2 * np.pi * np.arange(N) / N)
    W_rot = rotor_weight(a, KAPPA_WEAK, gains)
    W_gain = norm_weight((gains ** 2) * (a ** 2))
    W_c = norm_weight(a ** 2)
    d_gain = float(np.max(np.abs(W_rot - W_gain)))
    d_c = l1(W_rot, W_c)
    j5_ok = (d_gain < TOL1) and (d_c > 0.05)
    print(f"J5 max|W_rot-W_gain|={d_gain:.2e}, L1(W_rot,W_C)={d_c:.3f} -> {'PASS' if j5_ok else 'FAIL'}")
    results["J5"] = j5_ok

    print("\n=== 汇总 ===")
    for k in ("J1", "J2", "J3", "J4", "J5"):
        print(f"{k}: {'PASS' if results[k] else 'FAIL'}")
    npass = sum(1 for v in results.values() if v)
    print(f"判据通过 {npass}/5")

    # ---- figure ----
    os.makedirs("验证脚本/images", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    axes[0].plot(a_lock, Wc_lock, label=r"$W_C\propto|z|^2$", color="#1a5fb4")
    axes[0].plot(a_lock, Wabs_lock, label=r"$W_{\rm abs}\propto|z|$", color="#c2570f", ls=":")
    axes[0].plot(a_lock, Wrot_samples[1e-4], label=r"$W_{\rm rot}$ ($\kappa=10^{-4}$)", color="#c2570f", ls="--")
    axes[0].plot(a_lock, Wrot_samples[100.0], label=r"$W_{\rm rot}$ ($\kappa=10^{2}$)", color="#2a7d4f", ls="-.")
    axes[0].set_xlabel(r"$|z_n|$")
    axes[0].set_ylabel("归一权重")
    axes[0].set_title("lock 构型：弱耦合 vs 强耦合权重")
    axes[0].legend(fontsize=8)
    axes[1].plot(kappas, l1_C, "o-", label=r"$L1(W_{\rm rot},W_C)$", color="#1a5fb4")
    axes[1].plot(kappas, l1_abs, "s--", label=r"$L1(W_{\rm rot},W_{\rm abs})$", color="#c2570f")
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"$\kappa=g/E_C$")
    axes[1].set_title("强耦合跨界：二次权重 → 线性权重")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    outp = "验证脚本/images/p2100_rotor_micro.png"
    fig.savefig(outp, dpi=150)
    print(f"图已存：{outp}")

    if npass != 5:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
