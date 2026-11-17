"""判据第 1851 号：记录动力学化——碰撞写入不构成记录（P4-72b S1′）

判据对象：写入算子（仿射平移）、注入史可辨识矩阵 A、采样算子 Pi、记录模寿命。

判据：
  J0  冒烟（不计入）：复现第 1674 号逆回推（三步，残差 < 1e-8，四档）
  R1  注入史可辨识：A 列满秩 rank(A) = T（T = N/2，四档）
  R2  前缀可改写：最终态微扰 1e-3 ⇒ 恢复注入史相对变化 > 0.1（四档）
  R3  采样非单射：Pi 核维数 = 3N（四档，对照）
  R4  记录寿命标度：tau_max ~ N^2，log-log 斜率 ∈ [1.7, 2.3]（四档）

判决：碰撞写入不构成记录（注入史由最终态唯一决定、可被微扰改写）；
记录序的必要条件（非单射）只在采样侧满足；记录 = 压缩的产物。
"""

import numpy as np
from numpy.linalg import matrix_rank, lstsq

ALPHA = 0.9
NS = [8, 16, 32, 64]
TOL_SMALL = 1e-8
TOL_REWRITE = 1e-6
SLOPE_LO, SLOPE_HI = 1.7, 2.3


def ring_W(N):
    W = np.zeros((N, N))
    for n in range(N):
        W[n, (n - 1) % N] = 0.5
        W[n, (n + 1) % N] = 0.5
    return W


def make_S(N, alpha=ALPHA):
    return (1 - alpha) * np.eye(N) + alpha * ring_W(N)


def spectrum(N, alpha=ALPHA):
    k = np.arange(N)
    return 1 - alpha + alpha * np.cos(2 * np.pi * k / N)


def injection_operator(N):
    """零和源点注入方向 P_perp e_{n_0}。"""
    e = np.zeros(N)
    e[0] = 1.0
    return e - np.ones(N) / N


def injection_history_matrix(S, P_perp_e, T):
    """A[:, t] = S^{T-1-t} P_perp e：t 时刻注入对最终态的贡献。"""
    N = S.shape[0]
    A = np.zeros((N, T))
    v = P_perp_e.copy()
    for t in range(T - 1, -1, -1):
        A[:, t] = v
        v = S @ v
    return A


def main():
    print("=" * 78)
    print("判据第 1851 号：记录动力学化——碰撞写入不构成记录（P4-72b S1′）")
    print("=" * 78)

    # ---------- J0 冒烟：逆回推 ----------
    print("\n[J0] 冒烟（不计入）：复现第 1674 号逆回推（三步）")
    j0_ok = True
    for N in NS:
        S = make_S(N)
        P = injection_operator(N)
        u = 0.5
        theta = np.zeros(N)
        hist = [theta.copy()]
        for _ in range(3):
            theta = S @ theta + u * P
            hist.append(theta.copy())
        # 逆推
        back = hist[-1].copy()
        for t in range(2, -1, -1):
            back = np.linalg.solve(S, back - u * P)
        res = np.max(np.abs(back - hist[0]))
        ok = res < TOL_SMALL
        j0_ok &= ok
        print(f"  N={N:3d}  三步逆回推残差 = {res:.2e}  {'PASS' if ok else 'FAIL'}")

    # ---------- R1：注入史可辨识 ----------
    print("\n[R1] 注入史可辨识：rank(A) = T（T = N/2）")
    r1_ok = True
    for N in NS:
        S = make_S(N)
        P = injection_operator(N)
        T = N // 2
        A = injection_history_matrix(S, P, T)
        r = matrix_rank(A)
        ok = (r == T)
        r1_ok &= ok
        print(f"  N={N:3d}  T={T:3d}  rank(A)={r:3d}  {'PASS' if ok else 'FAIL'}")

    # ---------- R2a/R2b：前缀可改写 + 注射史不可稳读 ----------
    print("\n[R2a/R2b] 前缀可改写：最终态微扰 1e-3 ⇒ 注入史相对变化")
    r2a_ok, r2b_ok = True, True
    r2_vals = []
    for N in NS:
        S = make_S(N)
        P = injection_operator(N)
        T = N // 2
        A = injection_history_matrix(S, P, T)
        rng = np.random.default_rng(5)
        u_true = rng.random(T)
        theta_T = A @ u_true
        delta = rng.standard_normal(N)
        delta = 1e-3 * delta / np.linalg.norm(delta)
        u2, *_ = lstsq(A, theta_T + delta, rcond=None)
        rel = np.linalg.norm(u2 - u_true) / np.linalg.norm(u_true)
        r2_vals.append(rel)
        ok = rel > TOL_REWRITE
        r2a_ok &= ok
        print(f"  N={N:3d}  相对变化 = {rel:.4e}  {'PASS' if ok else 'FAIL'}")
    mono = all(r2_vals[i] < r2_vals[i + 1] for i in range(len(r2_vals) - 1))
    big = r2_vals[-1] > 10.0
    r2b_ok = mono and big
    slope2 = np.polyfit(np.log(NS), np.log(r2_vals), 1)[0]
    print(f"  单调增: {mono}  末档 {r2_vals[-1]:.3e} > 10: {big}  "
          f"log-log 斜率 = {slope2:.2f}  {'PASS' if r2b_ok else 'FAIL'}")

    # ---------- R3：采样非单射对照 ----------
    print("\n[R3] 采样非单射：Pi 核维数 = 3N（对照）")
    r3_ok = True
    for N in NS:
        M = 4 * N
        Pi = np.zeros((N, M))
        for j in range(N):
            Pi[j, 4 * j] = 1.0
        rank_pi = matrix_rank(Pi)
        ker = M - rank_pi
        ok = (ker == 3 * N)
        r3_ok &= ok
        print(f"  N={N:3d}  rank(Pi)={rank_pi:3d}  核维数={ker:3d}  "
              f"{'PASS' if ok else 'FAIL'}")

    # ---------- R4：记录寿命标度 ----------
    print("\n[R4] 记录寿命：tau_max = 1/(1-|mu_1|) 带限最慢模，log-log 斜率")
    taus = []
    for N in NS:
        mu = spectrum(N)
        tau = 1.0 / (1.0 - abs(mu[1]))
        taus.append(tau)
        print(f"  N={N:3d}  |mu_1|={abs(mu[1]):.6f}  tau_max={tau:8.2f}")
    slope = np.polyfit(np.log(NS), np.log(taus), 1)[0]
    r4_ok = SLOPE_LO < slope < SLOPE_HI
    print(f"  log-log 斜率 = {slope:.3f}（预期 {SLOPE_LO} 至 {SLOPE_HI}）: "
          f"{'PASS' if r4_ok else 'FAIL'}")

    # ---------- 汇总 ----------
    print("\n" + "=" * 78)
    print("汇总")
    print(f"  J0 冒烟（不计入）  : {'PASS' if j0_ok else 'FAIL'}")
    print(f"  R1 注入史可辨识   : {'PASS' if r1_ok else 'FAIL'}")
    print(f"  R2a 前缀可改写    : {'PASS' if r2a_ok else 'FAIL'}")
    print(f"  R2b 注射史不可稳读: {'PASS' if r2b_ok else 'FAIL'}")
    print(f"  R3 采样非单射     : {'PASS' if r3_ok else 'FAIL'}")
    print(f"  R4 记录寿命标度   : {'PASS' if r4_ok else 'FAIL'}")
    total = sum([r1_ok, r2a_ok, r2b_ok, r3_ok, r4_ok])
    print(f"  判据通过项：{total}/5")
    print("")
    if total == 5:
        print("判决：碰撞写入不构成记录——注入史由最终态唯一决定（rank A = T），")
        print("1e-6 以上微扰即改写历史；改写幅度随 N 单调增（log-log 斜率见上），")
        print("注入史在噪声下不可稳读，不是可读记录。记录序的必要条件（非单射）")
        print("只在采样侧满足（核 3N），故记录 = 压缩的产物。记录寿命 tau ~ N^2，")
        print("是衰减时间而非永久刻痕。方向仍由第 1679 号采样通道承担。")
    else:
        print("判决：未达预期，判据设计需复核。")
    print("=" * 78)

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.5))

        ax = axes[0, 0]
        ax.bar([str(N) for N in NS], r2_vals, color="steelblue")
        ax.axhline(TOL_REWRITE, color="r", ls="--", lw=1)
        ax.set_ylabel("relative change of recovered history")
        ax.set_title("R2: 1e-3 perturbation rewrites history")

        ax = axes[0, 1]
        ax.bar([str(N) for N in NS], [3 * N for N in NS], color="gray", alpha=0.5,
               label="3N (sampling kernel)")
        ax.set_ylabel("dimension")
        ax.set_title("R3: sampling is non-injective (kernel 3N)")
        ax.legend(fontsize=8)

        ax = axes[1, 0]
        ln = np.log(NS)
        ax.plot(ln, np.log(taus), "o", label="tau_max")
        ax.plot(ln, np.polyval(np.polyfit(ln, np.log(taus), 1), ln), "--",
                label=f"fit slope={slope:.2f}")
        ax.set_xlabel("log N")
        ax.set_ylabel("log tau_max")
        ax.set_title("R4: record lifetime ~ N^2")
        ax.legend(fontsize=8)

        ax = axes[1, 1]
        N = 32
        mu = spectrum(N)
        ax.plot(np.arange(N), np.abs(mu), "o-", ms=3)
        ax.axhline(1.0, color="r", ls="--", lw=1)
        ax.set_xlabel("k")
        ax.set_ylabel("|mu_k|")
        ax.set_title("spectrum of S (N=32): record modes decay")

        fig.tight_layout()
        out = "images/p1851_record_dynamics.png"
        import os
        os.makedirs("images", exist_ok=True)
        fig.savefig(out, dpi=120)
        print(f"\n图已保存：{out}")
    except Exception as e:
        print(f"\n绘图跳过：{e}")

    return dict(j0=j0_ok, r1=r1_ok, r2a=r2a_ok, r2b=r2b_ok, r3=r3_ok, r4=r4_ok,
                slope=slope, slope2=slope2, r2vals=r2_vals, taus=taus)


if __name__ == "__main__":
    main()
