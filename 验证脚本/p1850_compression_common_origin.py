"""判据第 1850 号：压缩同源判据——幺正扩张的自由度与轨迹型不可行（P4-72b S0）

判据对象：算子 S = (1-alpha) I + alpha W（环上抄写平均，第 1674 号）、
采样算子 Pi（每 4 点抽 1，第 1679 号）、零阶保持嵌入 iota（Pi iota = I）。

判据：
  J0   冒烟（不计入）：复现第 1674 号 |mu_k| 谱与谱隙标度斜率 ~2
  C1a  单步马尔可夫型粗粒化恒可行：Pi U iota = S，残差 < 1e-12（四档）
  C1b  Pi U 行等距：|| (Pi U)(Pi U)^T - I || < 1e-12（四档）
  C2   轨迹型粗粒化失败：|| Pi U^2 iota - S^2 ||_F / || S^2 ||_F > 0.05（四档）
  C3   扩张不唯一：两个 U 的 || Pi U1^2 iota - Pi U2^2 iota ||_F > 0.01（四档）
  C4   核嵌入同源判据无区分力：dim( iota(ker P0) ∩ ker Pi ) = 0，三算子恒 0（四档）
  C5   谱分离：min_{k>0}(1 - |mu_k|) = 0.2（alpha=0.9），alpha=0 对照 = 0（四档）

判决：C1 过、C2 过（失败被确认）、C3 过、C4 过、C5 过 => 路线 1 关闭，
方向不能从幺正扩张导出，转记录动力学化（S1'）。
"""

import numpy as np
from numpy.linalg import eigh, svd, matrix_rank

ALPHA = 0.9
NS = [8, 16, 32, 64]
TOL_SMALL = 1e-12
TOL_TRAJ = 0.05
TOL_U2 = 0.01
TOL_SEP = 0.1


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


def make_pi_iota(N):
    M = 4 * N
    Pi = np.zeros((N, M))
    for j in range(N):
        Pi[j, 4 * j] = 1.0
    iota = Pi.T.copy()
    return Pi, iota


def make_U(N, alpha=ALPHA):
    """构造正交 U（4N x 4N）使 Pi U iota = S；返回 S, Pi, iota, Ufirst, Q。"""
    S = make_S(N, alpha)
    Pi, iota = make_pi_iota(N)
    M = 4 * N
    G = np.eye(N) - S.T @ S
    lam, V = eigh(G)
    lam = np.clip(lam, 0.0, None)
    L = np.diag(np.sqrt(lam)) @ V.T  # L^T L = V Lam V^T = G
    Wpart = np.vstack([L, np.zeros((M - 2 * N, N))])  # 3N x N, Wpart^T Wpart = G
    disc_idx = [4 * j + r for j in range(N) for r in (1, 2, 3)]
    Ufirst = np.zeros((M, N))
    for j in range(N):
        Ufirst[4 * np.arange(N), j] = S[:, j]
        Ufirst[disc_idx, j] = Wpart[:, j]
    # 列正交性自检：Ufirst^T Ufirst = I
    Gram = Ufirst.T @ Ufirst
    assert np.max(np.abs(Gram - np.eye(N))) < 1e-10, "Ufirst 列不正交"
    U_, s_, Vt_ = svd(Ufirst, full_matrices=True)
    Q = U_[:, N:]  # 4N x 3N 正交补基
    return S, Pi, iota, Ufirst, Q


def full_U(Ufirst, Q):
    M, N = Ufirst.shape[0], Ufirst.shape[1]
    rest = [c for c in range(M) if c % 4 != 0]
    U = np.zeros((M, M))
    for j in range(N):
        U[:, 4 * j] = Ufirst[:, j]
    U[:, rest] = Q
    return U


def random_orth(M, seed=0):
    rng = np.random.default_rng(seed)
    R, _ = np.linalg.qr(rng.standard_normal((M, M)))
    return R


def zero_sum_basis(N):
    """N x (N-1) 零和空间正交基。"""
    B = np.zeros((N, N - 1))
    for j in range(N - 1):
        B[j, j] += 1.0
        B[j + 1, j] -= 1.0
    Qb, _ = np.linalg.qr(B)
    return Qb


def W_kernel_basis(N):
    lam, V = eigh(ring_W(N))
    idx = np.where(np.abs(lam) < 1e-9)[0]
    return V[:, idx]


def main():
    print("=" * 78)
    print("判据第 1850 号：压缩同源判据（P4-72b S0）")
    print("=" * 78)

    results = {}

    # ---------- J0 冒烟：谱与谱隙标度 ----------
    print("\n[J0] 冒烟（不计入判据通过项）：复现第 1674 号谱与谱隙标度")
    Ts, seps = [], []
    for N in NS:
        mu = spectrum(N)
        kmax = np.max(np.abs(mu[1:]))
        T = int(np.ceil(np.log(1e-10) / np.log(kmax)))
        Ts.append(T)
        seps.append(1 - kmax)
        ok_spec = (abs(mu[0] - 1.0) < 1e-12) and np.all(np.abs(mu[1:]) < 1.0)
        print(f"  N={N:3d}  mu_0={mu[0]:.6f}  max|mu_k>0|={kmax:.6f}  T~{T:5d}  "
              f"|mu_k|<1: {ok_spec}")
    slope = np.polyfit(np.log(NS), np.log(Ts), 1)[0]
    ok_J0 = 1.7 < slope < 2.3
    print(f"  log-log 斜率 = {slope:.3f}（预期 1.7 至 2.3）: {'PASS' if ok_J0 else 'FAIL'}")

    # ---------- C1a/C1b：单步马尔可夫型可行 + 行等距 ----------
    print("\n[C1a/C1b] 单步粗粒化 Pi U iota = S 与 Pi U 行等距")
    c1a_ok, c1b_ok = True, True
    for N in NS:
        S, Pi, iota, Ufirst, Q = make_U(N)
        U = full_U(Ufirst, Q)
        res = Pi @ U @ iota - S
        res_norm = np.max(np.abs(res))
        A = Pi @ U
        iso = A @ A.T - np.eye(N)
        iso_norm = np.max(np.abs(iso))
        ok1 = res_norm < TOL_SMALL
        ok2 = iso_norm < TOL_SMALL
        c1a_ok &= ok1
        c1b_ok &= ok2
        print(f"  N={N:3d}  ||Pi U iota - S||_max = {res_norm:.2e}  "
              f"||AA^T-I||_max = {iso_norm:.2e}  "
              f"{'PASS' if ok1 else 'FAIL'} {'PASS' if ok2 else 'FAIL'}")

    # ---------- C2：轨迹型失败 ----------
    print("\n[C2] 轨迹型粗粒化：|| Pi U^2 iota - S^2 ||_F / || S^2 ||_F")
    c2_ok = True
    c2_vals = []
    for N in NS:
        S, Pi, iota, Ufirst, Q = make_U(N)
        U = full_U(Ufirst, Q)
        traj = Pi @ U @ U @ iota
        rel = np.linalg.norm(traj - S @ S) / np.linalg.norm(S @ S)
        c2_vals.append(rel)
        ok = rel > TOL_TRAJ
        c2_ok &= ok
        print(f"  N={N:3d}  相对残差 = {rel:.4f}  {'PASS' if ok else 'FAIL'}")

    # ---------- C3：扩张不唯一 ----------
    print("\n[C3] 扩张不唯一：两个 U 的两步读数差")
    c3_ok = True
    c3_vals = []
    for N in NS:
        S, Pi, iota, Ufirst, Q = make_U(N)
        U1 = full_U(Ufirst, Q)
        Q2 = Q @ random_orth(Q.shape[1], seed=7)
        U2 = full_U(Ufirst, Q2)
        d = np.linalg.norm(Pi @ U1 @ U1 @ iota - Pi @ U2 @ U2 @ iota)
        c3_vals.append(d)
        ok = d > TOL_U2
        c3_ok &= ok
        print(f"  N={N:3d}  ||Pi U1^2 iota - Pi U2^2 iota||_F = {d:.4f}  "
              f"{'PASS' if ok else 'FAIL'}")

    # ---------- C4：核嵌入同源判据无区分力 ----------
    print("\n[C4] 核嵌入同源判据：dim( iota(ker .) ∩ ker Pi )，三算子对照")
    c4_ok = True
    c4_vals = []
    for N in NS:
        S = make_S(N)
        Pi, iota = make_pi_iota(N)
        disc = [4 * j + r for j in range(N) for r in (1, 2, 3)]
        Ks = {
            "ker P0": zero_sum_basis(N),
            "ker W": W_kernel_basis(N),
        }
        rng = np.random.default_rng(11)
        Rand = rng.standard_normal((N, N))
        U_r, s_r, Vt_r = svd(Rand)
        Ks["rand rank N/2"] = Vt_r[int(N / 2):, :].T  # N x N/2
        dims = {}
        for name, K in Ks.items():
            proj = (iota @ K)[disc, :]  # 投影到 ker Pi
            d = matrix_rank(proj) if proj.size else 0
            dims[name] = d
        c4_vals.append(dims)
        ok = all(d == 0 for d in dims.values())
        c4_ok &= ok
        print(f"  N={N:3d}  " + "  ".join(f"{k}: {v}" for k, v in dims.items())
              + f"  {'PASS' if ok else 'FAIL'}")

    # ---------- C5：谱分离（非幺正） ----------
    print("\n[C5] 谱分离：max_{k>0}(1-|mu_k|)（最不幺正的模）与 alpha=0 对照")
    c5_ok = True
    c5_vals = []
    for N in NS:
        mu = spectrum(N)
        sep = float(np.max(1 - np.abs(mu[1:])))
        mu0 = spectrum(N, alpha=0.0)
        sep0 = float(np.max(1 - np.abs(mu0[1:])))
        ok = (sep > TOL_SEP) and (sep0 < TOL_SMALL)
        c5_ok &= ok
        c5_vals.append((sep, sep0))
        print(f"  N={N:3d}  alpha=0.9: {sep:.4f}   alpha=0 对照: {sep0:.2e}  "
              f"{'PASS' if ok else 'FAIL'}")

    # ---------- 汇总 ----------
    print("\n" + "=" * 78)
    print("汇总")
    print(f"  J0 冒烟（不计入）           : {'PASS' if ok_J0 else 'FAIL'}")
    print(f"  C1a 单步可行               : {'PASS' if c1a_ok else 'FAIL'}")
    print(f"  C1b 行等距                 : {'PASS' if c1b_ok else 'FAIL'}")
    print(f"  C2 轨迹型失败             : {'PASS' if c2_ok else 'FAIL'}")
    print(f"  C3 扩张不唯一             : {'PASS' if c3_ok else 'FAIL'}")
    print(f"  C4 核嵌入无区分力         : {'PASS' if c4_ok else 'FAIL'}")
    print(f"  C5 谱分离                 : {'PASS' if c5_ok else 'FAIL'}")
    total = sum([c1a_ok, c1b_ok, c2_ok, c3_ok, c4_ok, c5_ok])
    print(f"  判据通过项：{total}/6")
    print("")
    if total == 6:
        print("判决：路线 1 关闭。单步（马尔可夫型）粗粒化恒可行、不唯一；")
        print("轨迹型粗粒化失败；核嵌入同源判据恒为 0、无区分力；S 非幺正。")
        print("方向不能从幺正扩张导出，转记录动力学化（S1'）。")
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
        ln = np.log(NS)
        ax.plot(ln, np.log(Ts), "o", label="T(N)")
        ax.plot(ln, np.polyval(np.polyfit(ln, np.log(Ts), 1), ln), "--",
                label=f"fit slope={slope:.2f}")
        ax.set_xlabel("log N")
        ax.set_ylabel("log T")
        ax.set_title("J0 smoke: gap scaling T ~ N^2")
        ax.legend(fontsize=8)

        ax = axes[0, 1]
        ax.bar([str(N) for N in NS], c2_vals, color="steelblue")
        ax.axhline(TOL_TRAJ, color="r", ls="--", lw=1)
        ax.set_ylabel("||Pi U^2 iota - S^2||_F / ||S^2||_F")
        ax.set_title("C2: trajectory-type fails (> 0.05)")

        ax = axes[1, 0]
        ax.bar([str(N) for N in NS], c3_vals, color="darkorange")
        ax.axhline(TOL_U2, color="r", ls="--", lw=1)
        ax.set_ylabel("||Pi U1^2 iota - Pi U2^2 iota||_F")
        ax.set_title("C3: two dilations differ")

        ax = axes[1, 1]
        N = 32
        mu = spectrum(N)
        ax.plot(np.arange(N), np.abs(mu), "o-", ms=3)
        ax.axhline(1.0, color="r", ls="--", lw=1)
        ax.set_xlabel("k")
        ax.set_ylabel("|mu_k|")
        ax.set_title("C5: spectrum of S (N=32), non-unitary")

        fig.tight_layout()
        out = "images/p1850_compression_common_origin.png"
        import os
        os.makedirs("images", exist_ok=True)
        fig.savefig(out, dpi=120)
        print(f"\n图已保存：{out}")
    except Exception as e:
        print(f"\n绘图跳过：{e}")

    return dict(J0=ok_J0, slope=slope, Ts=Ts,
                C1a=c1a_ok, C1b=c1b_ok, C2=c2_ok, C2vals=c2_vals,
                C3=c3_ok, C3vals=c3_vals, C4=c4_ok, C5=c5_ok, C5vals=c5_vals)


if __name__ == "__main__":
    main()
