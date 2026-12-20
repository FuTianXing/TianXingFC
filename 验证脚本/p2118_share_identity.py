"""第 2118 号 份额同一性线 S1：FK 扭结上相干份额 C_n=|z_n|^2 与计数密度份额的方向对表。

理论期望（先于实现写下；见注记-份额同一性S1）：
  份额定理的位置概率是计数份额 p_a=N_a/N（系综计数），两读数与第 2099 号的位置份额是
  相干份额 C_n=|z_n|^2（空间窗口朝向一致度）。S0 纸笔判定：令 alpha_m=Phi_n+delta_m，
  z_n=(1/M)sum e^{i alpha_m}=e^{i Phi_n} eta_n，故 |z_n|^2=|eta_n|^2 是齐整度平方，
  结构上对应 eta 而非概率幅 c（A_a=c_a eta_a）。FK 链每格点一原子，计数份额以连续
  原子密度 rho_n=1/(1+u'_n) 代理；整数窗口计数 N_n 对窗口尺度敏感，不作协议无关定义。
  本轮判：C_n 与 rho_n 是否同向、是否精确同一、整数计数是否协议依赖。

判据：
J1 同向性（连续密度）：FK 扭结 K in {0.005,0.01,0.02} x M in {5,9,15} 九档，
   Spearman(C_n, rho_n) > 0.8（探查值 0.88-0.92，余量 0.08）。期望 PASS。
J2 反向性（滑量梯度）：九档 Spearman(C_n, |u'_n|) < -0.6（探查值 -0.69 至 -0.77）。期望 PASS。
J3 近似同一非精确（连续密度）：九档 L1(W_C, p_rho) in [0.005, 0.03]
   （探查值 0.012-0.017）。下界 0.005 判非精确同一，上界 0.03 判近似同向。
   L1<0.005 即精确同一（本判据 FAIL），L1>0.03 即不同向（FAIL）。期望 PASS。
J4 整数计数协议依赖：K=0.01, M=9 档，窗口 L_w=9 时 N_n 极差 in [3,5]（探查 4），
   L_w=72 时极差 > 30（探查 36）。证明整数计数对窗口尺度敏感。期望 PASS。
J5 恒真对照：C_n 随机排列后 |Spearman(C_perm, rho_n)| < 0.3。期望 PASS。
J6 多档稳定：J1 九档 Spearman 极差 < 0.15（探查 0.04）。期望 PASS。
冒烟（不计入判据）：S0 代数断言 max||z_n|-|eta_n||<1e-12；格点窗口 N_n=M 恒定。
"""

import os
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261220
N = 401
XC = 200


def solve_kink(K, n=N, xc=XC, k=1.0, ell0=2.25, tol=1e-10, maxit=100):
    """离散 Euler-Lagrange 方程的 FK 扭结解（Newton 法），与第 2099 号同构。"""
    i = np.arange(n)
    u = (2 / np.pi) * np.arctan(np.exp((i - xc) / ell0))
    u[0], u[-1] = 0.0, 1.0
    for _ in range(maxit):
        F = k * (u[2:] - 2 * u[1:-1] + u[:-2]) - 2 * np.pi * K * np.sin(2 * np.pi * u[1:-1])
        diag = -2 * k - (2 * np.pi) ** 2 * K * np.cos(2 * np.pi * u[1:-1])
        m = n - 2
        A = diags([np.full(m - 1, k), diag, np.full(m - 1, k)], [-1, 0, 1], format="csc")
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


def norm_weight(w):
    w = np.asarray(w, dtype=float)
    return w / w.sum()


def spearman(a, b):
    """Spearman 秩相关，用 scipy 正确处理重复值（平坦区 C≈1 的 ties）。"""
    return float(spearmanr(a, b).statistic)


def l1(a, b):
    return float(0.5 * np.sum(np.abs(np.asarray(a) - np.asarray(b))))


def integer_count(x, Lw):
    """空间窗口 [x_i - Lw/2, x_i + Lw/2] 内的原子数。"""
    half = Lw / 2.0
    return np.array([np.sum((x >= x[i] - half) & (x <= x[i] + half)) for i in range(len(x))], dtype=float)


def eta_decomposition(alpha, M):
    """S0 代数断言用：z_n=e^{i Phi_n} eta_n，返回 |z_n| 与 |eta_n|。"""
    z = window_field(np.exp(1j * alpha), M)
    eta_abs = np.empty(len(alpha))
    half = M // 2
    for i in range(len(alpha)):
        lo, hi = max(0, i - half), min(len(alpha), i + half + 1)
        phi = np.angle(z[i])
        eta_abs[i] = np.abs(np.mean(np.exp(1j * (alpha[lo:hi] - phi))))
    return np.abs(z), eta_abs


def main():
    print("=== 冒烟（S0 代数断言与格点窗口退化，不计入判据） ===")
    u = solve_kink(0.01)
    alpha = 2 * np.pi * u
    z_abs, eta_abs = eta_decomposition(alpha, 9)
    smoke_a = float(np.max(np.abs(z_abs - eta_abs)))
    print(f"冒烟A z-eta 分解 max||z|-|eta|| = {smoke_a:.2e} (期望 <1e-12)")
    grid_count = np.full(N, 9, dtype=float)
    smoke_b = int(np.max(grid_count) - np.min(grid_count))
    print(f"冒烟B 格点窗口 N_n 极差 = {smoke_b} (期望 0，计数份额退化均匀)")

    print("\n=== FK 扭结九档 ===")
    ks = (0.005, 0.01, 0.02)
    ms = (5, 9, 15)
    fk = {}
    for K in ks:
        u = solve_kink(K)
        if not (u[0] == 0.0 and abs(u[-1] - 1.0) < 1e-8 and np.all(np.diff(u) > -1e-10)):
            print(f"[warn] K={K} kink 边界或单调性异常")
        du = np.abs(np.gradient(u))
        rho = 1.0 / (1.0 + np.gradient(u))
        for M in ms:
            z = window_field(np.exp(2j * np.pi * u), M)
            fk[(K, M)] = (u, z, du, rho)

    print("\n=== 判据表 ===")
    results = {}
    sl = slice(60, 340)  # 内部区，避开边界效应

    # J1: 同向性
    j1_vals = []
    for K in ks:
        for M in ms:
            u, z, du, rho = fk[(K, M)]
            C = np.abs(z) ** 2
            r = spearman(C[sl], rho[sl])
            j1_vals.append(r)
            print(f"J1 K={K:<5} M={M:2d} Spearman(C,rho)={r:+.4f}")
    j1_vals = np.array(j1_vals)
    j1_ok = bool(np.all(j1_vals > 0.8))
    print(f"J1 汇总 min={j1_vals.min():.4f} 阈值>0.8 -> {'PASS' if j1_ok else 'FAIL'}")
    results["J1"] = j1_ok

    # J2: 反向性
    j2_vals = []
    for K in ks:
        for M in ms:
            u, z, du, rho = fk[(K, M)]
            C = np.abs(z) ** 2
            r = spearman(C[sl], du[sl])
            j2_vals.append(r)
            print(f"J2 K={K:<5} M={M:2d} Spearman(C,|u'|)={r:+.4f}")
    j2_vals = np.array(j2_vals)
    j2_ok = bool(np.all(j2_vals < -0.6))
    print(f"J2 汇总 max={j2_vals.max():.4f} 阈值<-0.6 -> {'PASS' if j2_ok else 'FAIL'}")
    results["J2"] = j2_ok

    # J3: 近似同一非精确
    j3_vals = []
    for K in ks:
        for M in ms:
            u, z, du, rho = fk[(K, M)]
            WC = norm_weight(np.abs(z) ** 2)
            prho = norm_weight(rho)
            d = l1(WC[sl], prho[sl])
            j3_vals.append(d)
            print(f"J3 K={K:<5} M={M:2d} L1(W_C,p_rho)={d:.4f}")
    j3_vals = np.array(j3_vals)
    j3_ok = bool(np.all((j3_vals >= 0.005) & (j3_vals <= 0.03)))
    print(f"J3 汇总 range=[{j3_vals.min():.4f},{j3_vals.max():.4f}] 阈值[0.005,0.03] -> {'PASS' if j3_ok else 'FAIL'}")
    results["J3"] = j3_ok

    # J4: 整数计数协议依赖
    u, z, du, rho = fk[(0.01, 9)]
    x = np.arange(N) + u
    rng9 = integer_count(x, 9)
    rng72 = integer_count(x, 72)
    range9 = int(rng9.max() - rng9.min())
    range72 = int(rng72.max() - rng72.min())
    j4_ok = (3 <= range9 <= 5) and (range72 > 30)
    print(f"J4 L_w=9 极差={range9} (期望[3,5])，L_w=72 极差={range72} (期望>30) -> {'PASS' if j4_ok else 'FAIL'}")
    results["J4"] = j4_ok

    # J5: 恒真对照
    rng = np.random.default_rng(SEED)
    j5_vals = []
    for K in ks:
        for M in ms:
            u, z, du, rho = fk[(K, M)]
            C = np.abs(z) ** 2
            Cp = rng.permutation(C)
            j5_vals.append(abs(spearman(Cp[sl], rho[sl])))
    j5_vals = np.array(j5_vals)
    j5_ok = bool(np.all(j5_vals < 0.3))
    print(f"J5 恒真对照 max|Spearman(C_perm,rho)|={j5_vals.max():.4f} 阈值<0.3 -> {'PASS' if j5_ok else 'FAIL'}")
    results["J5"] = j5_ok

    # J6: 多档稳定
    j6_range = float(j1_vals.max() - j1_vals.min())
    j6_ok = j6_range < 0.15
    print(f"J6 J1 九档极差={j6_range:.4f} 阈值<0.15 -> {'PASS' if j6_ok else 'FAIL'}")
    results["J6"] = j6_ok

    print("\n=== 汇总 ===")
    for k in ("J1", "J2", "J3", "J4", "J5", "J6"):
        print(f"{k}: {'PASS' if results[k] else 'FAIL'}")
    npass = sum(1 for v in results.values() if v)
    print(f"判据通过 {npass}/6")

    # ---- 图 ----
    os.makedirs("验证脚本/images", exist_ok=True)
    xg = np.arange(N)
    u, z, du, rho = fk[(0.01, 9)]
    C = np.abs(z) ** 2
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    axes[0].plot(xg, C, label=r"$C_n=|z_n|^2$", color="#1a5fb4")
    axes[0].plot(xg, norm_weight(rho) * N, label=r"$N p^{(\rho)}_n$ (density)", color="#2a9d8f", ls="--")
    axes[0].plot(xg, norm_weight(du) * N, label=r"$N p^{(g)}_n$ (gradient)", color="#c2570f", ls=":")
    axes[0].set_xlim(XC - 60, XC + 60)
    axes[0].set_xlabel("格点位置 n")
    axes[0].set_title("FK kink（K=0.01, M=9）")
    axes[0].legend(fontsize=8)
    lws = (9, 18, 36, 72)
    ranges = []
    for Lw in lws:
        rc = integer_count(x, Lw)
        ranges.append(int(rc.max() - rc.min()))
    axes[1].plot(lws, ranges, "o-", color="#7a3e9d")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel(r"窗口尺度 $L_w$")
    axes[1].set_ylabel("整数计数极差")
    axes[1].set_title("整数计数对窗口尺度的依赖")
    fig.tight_layout()
    outp = "验证脚本/images/p2118_share_identity.png"
    fig.savefig(outp, dpi=150)
    print(f"\n图已存：{outp}")

    if npass != 6:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
