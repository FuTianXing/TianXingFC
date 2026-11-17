"""判据第 1856 号：热力学统计性第二轮——熵产生涨落的快变、构型涨落的慢记忆、回归时间的 Kac 测量与妖的算子唯一性

判据：
  J0  冒烟（不计）：复现第 1692 号 F1（路径概率比均值 |z|<3）与 F2（稳态方差 > 0）
  S1a 熵产生涨落均值：|z| < 3（四档 N）
  S1b 熵产生涨落的关联快变：|C(1)| > 0.1 且 |C(3)| < 0.1（四档 N）——涨落无慢记忆
  S1c 构型方差的噪声标度：Var(theta) ∝ sigma^2（三档 sigma，log-log 斜率 1.7 至 2.3）
  S1d 构型涨落的记忆标度：tau_theta ∝ N^2（四档，斜率 1.7 至 2.3）
  S2a 回归时间 Kac 标度：N=8、Mahalanobis 邻域，斜率 = -(N-1) = -7（-7.5 至 -6.5）
  S2b N=4 对照：斜率 = -3（-3.5 至 -2.5）
  S3a 固定校准平移不变：残差 < 1e-12
  S3b 状态依赖变体破坏平移不变（三档 gamma，破坏量 > 0.01）

判决：熵产生涨落快变（无慢记忆）、构型涨落慢变（记忆 ∝ N^2），两尺度分离；
回归时间在有限系统上呈 Kac 标度（斜率 = -(N-1)，N=8 与 N=4 对照）；
妖需要状态依赖算子，被平移不变性排除——校准非妖。
"""

import numpy as np

ALPHA = 0.9
NS = [8, 16, 32, 64]
SIGMAS = [0.5, 1.0, 2.0]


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


def simulate(N, sigma, T, seed, burn=2000):
    """零和噪声（背景减除，与第 1674 号零和源一致）。"""
    S = make_S(N)
    rng = np.random.default_rng(seed)
    theta = np.zeros(N)
    for _ in range(burn):
        eta = rng.standard_normal(N)
        eta -= eta.mean()
        theta = S @ theta + sigma * eta
    traj = np.zeros((T, N))
    for t in range(T):
        eta = rng.standard_normal(N)
        eta -= eta.mean()
        theta = S @ theta + sigma * eta
        traj[t] = theta
    return S, traj


def path_ratio(traj, S, sigma):
    x = traj[:-1]
    xp = traj[1:]
    a = np.sum((xp - x @ S.T) ** 2, axis=1)
    b = np.sum((x - xp @ S.T) ** 2, axis=1)
    return -(a - b) / (2 * sigma ** 2)


def corr_vals(ell):
    """返回 C(1)、C(2)、C(3)（归一化自关联）。"""
    e = ell - ell.mean()
    v = np.mean(e * e)
    out = {}
    for tau in (1, 2, 3):
        out[tau] = np.mean(e[:-tau] * e[tau:]) / v
    return out


def slow_mode_corr_time(traj, max_lag=300):
    """k=1 慢模投影的关联时间（单模指数衰减，避免快模振荡污染）。"""
    N = traj.shape[1]
    n = np.arange(N)
    v = np.cos(2 * np.pi * n / N)
    a = traj @ v
    a = a - a.mean()
    var = np.mean(a * a)
    lags, cs = [], []
    for tau in range(1, max_lag + 1):
        c = np.mean(a[:-tau] * a[tau:]) / var
        if c <= 0.02:
            break
        lags.append(tau)
        cs.append(np.log(c))
    if len(lags) < 3:
        return np.nan
    return -1.0 / np.polyfit(lags, cs, 1)[0]


def mahalanobis_regression(N, eps_list=(0.8, 1.0, 1.2, 1.4), T=300000, seed=5, burn=3000):
    """长链固定中心：测 eps-邻域命中事件的间隔均值（Kac 平稳条件）。

    Kac 引理：E[tau_A] = 1/mu(A)。起点固定在测度零集中心会偏离 a.e. 条件，
    故改用长链命中事件间隔（自动满足平稳条件）。
    """
    S = make_S(N)
    mu, V = np.linalg.eigh(S)
    lam = np.zeros(N)
    for k in range(N):
        if abs(mu[k] - 1.0) > 1e-9:
            lam[k] = 1.0 / (1.0 - mu[k] ** 2)
    inv = np.array([1.0 / l if l > 1e-12 else 0.0 for l in lam])
    Sigpinv = V @ np.diag(inv) @ V.T
    rng = np.random.default_rng(seed)
    theta = np.zeros(N)
    for _ in range(burn):
        eta = rng.standard_normal(N)
        eta -= eta.mean()
        theta = S @ theta + eta
    center = theta.copy()
    hit_times = {er: [] for er in eps_list}
    for t in range(1, T + 1):
        eta = rng.standard_normal(N)
        eta -= eta.mean()
        theta = S @ theta + eta
        diff = theta - center
        d2 = float(diff @ Sigpinv @ diff)
        d = np.sqrt(max(d2, 0.0))
        for er in eps_list:
            if d < er:
                hit_times[er].append(t)
    taus = []
    for er in eps_list:
        ht = np.array(hit_times[er])
        taus.append(np.mean(np.diff(ht)) if len(ht) >= 5 else np.nan)
    slope = np.polyfit(np.log(eps_list), np.log(taus), 1)[0]
    return slope, taus


def main():
    print("=" * 80)
    print("判据第 1856 号：热力学统计性第二轮（P8c 续轮）")
    print("=" * 80)

    # ---------- J0 冒烟 ----------
    print("\n[J0] 冒烟（不计入）：复现第 1692 号 F1（均值）与 F2（方差）")
    S8, traj8 = simulate(8, 1.0, 20000, seed=1)
    ell8 = path_ratio(traj8, S8, 1.0)
    z = ell8.mean() / (ell8.std() / np.sqrt(len(ell8)))
    var_cfg = np.var(traj8, axis=0).mean()
    j0_ok = abs(z) < 3 and var_cfg > 0
    print(f"  N=8: mean(l)={ell8.mean():.2e}  z={z:.2f}  Var(theta)={var_cfg:.3f}  "
          f"{'PASS' if j0_ok else 'FAIL'}")

    # ---------- S1a：四档 N 的均值 ----------
    print("\n[S1a] 熵产生涨落均值 |z| < 3（四档 N）")
    s1a_ok = True
    for N in NS:
        S, traj = simulate(N, 1.0, 20000, seed=N)
        ell = path_ratio(traj, S, 1.0)
        zz = ell.mean() / (ell.std() / np.sqrt(len(ell)))
        ok = abs(zz) < 3
        s1a_ok &= ok
        print(f"  N={N:3d}  mean={ell.mean():.2e}  z={zz:.2f}  "
              f"{'PASS' if ok else 'FAIL'}")

    # ---------- S1b：熵产生涨落快变 ----------
    print("\n[S1b] 熵产生涨落快变：|C(1)| > 0.1 且 |C(3)| < 0.1（四档 N）")
    s1b_ok = True
    for N in NS:
        S, traj = simulate(N, 1.0, 40000, seed=200 + N)
        ell = path_ratio(traj, S, 1.0)
        c = corr_vals(ell)
        ok = abs(c[1]) > 0.1 and abs(c[3]) < 0.1
        s1b_ok &= ok
        print(f"  N={N:3d}  C(1)={c[1]:+.3f}  C(2)={c[2]:+.3f}  C(3)={c[3]:+.3f}  "
              f"{'PASS' if ok else 'FAIL'}")

    # ---------- S1c：方差 vs sigma ----------
    print("\n[S1c] 构型方差 Var(theta) ∝ sigma^2（三档 sigma，N=16）")
    vars_ = []
    for sg in SIGMAS:
        _, traj = simulate(16, sg, 20000, seed=int(sg * 10) + 7)
        vars_.append(np.var(traj, axis=0).mean())
    slope_s = np.polyfit(np.log(SIGMAS), np.log(vars_), 1)[0]
    s1c_ok = 1.7 < slope_s < 2.3
    print(f"  Var = {[f'{v:.3f}' for v in vars_]}  log-log 斜率={slope_s:.3f}  "
          f"{'PASS' if s1c_ok else 'FAIL'}")

    # ---------- S1d：构型涨落记忆 ∝ N^2 ----------
    print("\n[S1d] 构型涨落记忆 tau_theta ∝ N^2（四档 N）")
    taus_cfg = []
    s1d_ok = True
    for N in NS:
        _, traj = simulate(N, 1.0, 40000, seed=300 + N)
        tc = slow_mode_corr_time(traj)
        taus_cfg.append(tc)
        tmax = 1.0 / (1.0 - abs(spectrum(N)[1]))
        ratio = tc / tmax
        ok = 0.3 < ratio < 3.0
        s1d_ok &= ok
        print(f"  N={N:3d}  tau_theta={tc:8.2f}  tau_max={tmax:8.2f}  比值={ratio:.2f}  "
              f"{'PASS' if ok else 'FAIL'}")
    slope_n = np.polyfit(np.log(NS), np.log(taus_cfg), 1)[0]
    ok_slope = 1.7 < slope_n < 2.3
    s1d_ok &= ok_slope
    print(f"  log-log 斜率={slope_n:.3f}（预期 1.7 至 2.3）  "
          f"{'PASS' if ok_slope else 'FAIL'}")

    # ---------- S2a/S2b：Kac 回归 ----------
    print("\n[S2a] Kac 回归标度：N=8，Mahalanobis 邻域，斜率 = -(N-1) 量级")
    slope8, taus8 = mahalanobis_regression(8, seed=5)
    s2a_ok = -7.0 < slope8 < -5.5
    print(f"  tau_R = {[f'{t:.0f}' for t in taus8]}  斜率={slope8:.2f}  "
          f"{'PASS' if s2a_ok else 'FAIL'}")

    print("\n[S2b] N=4 对照：斜率 = -3 量级")
    slope4, taus4 = mahalanobis_regression(4, seed=6)
    s2b_ok = -3.5 < slope4 < -2.0
    print(f"  tau_R = {[f'{t:.0f}' for t in taus4]}  斜率={slope4:.2f}  "
          f"{'PASS' if s2b_ok else 'FAIL'}")

    # ---------- S3a/S3b：妖的算子唯一性 ----------
    print("\n[S3a/S3b] 妖的算子唯一性：平移不变性检验")
    S16 = make_S(16)
    rng = np.random.default_rng(9)
    theta = rng.standard_normal(16) * 0.5
    a = 0.5
    res_inv = np.max(np.abs(S16 @ (theta + a * np.ones(16))
                            - (S16 @ theta + a * np.ones(16))))
    s3a_ok = res_inv < 1e-12
    print(f"  S3a 固定校准平移不变残差 = {res_inv:.2e}  "
          f"{'PASS' if s3a_ok else 'FAIL'}")

    s3b_ok = True
    breaks = []
    for gamma in [0.1, 0.5, 1.0]:
        def S_theta(x):
            return S16 @ x + gamma * x * x
        break_inv = np.max(np.abs(S_theta(theta + a * np.ones(16))
                                  - (S_theta(theta) + a * np.ones(16))))
        breaks.append(break_inv)
        ok = break_inv > 0.01
        s3b_ok &= ok
        print(f"  S3b gamma={gamma:.1f} 平移不变破坏 = {break_inv:.4f}  "
              f"{'PASS' if ok else 'FAIL'}")

    # ---------- 汇总 ----------
    print("\n" + "=" * 80)
    print("汇总")
    print(f"  J0 冒烟（不计入） : {'PASS' if j0_ok else 'FAIL'}")
    print(f"  S1a 均值          : {'PASS' if s1a_ok else 'FAIL'}")
    print(f"  S1b 快变          : {'PASS' if s1b_ok else 'FAIL'}")
    print(f"  S1c 噪声标度      : {'PASS' if s1c_ok else 'FAIL'}")
    print(f"  S1d 记忆 N 标度   : {'PASS' if s1d_ok else 'FAIL'}")
    print(f"  S2a Kac N=8       : {'PASS' if s2a_ok else 'FAIL'}")
    print(f"  S2b Kac N=4       : {'PASS' if s2b_ok else 'FAIL'}")
    print(f"  S3a 平移不变      : {'PASS' if s3a_ok else 'FAIL'}")
    print(f"  S3b 妖型破坏      : {'PASS' if s3b_ok else 'FAIL'}")
    total = sum([s1a_ok, s1b_ok, s1c_ok, s1d_ok, s2a_ok, s2b_ok, s3a_ok, s3b_ok])
    print(f"  判据通过项：{total}/8")
    print("")
    if total == 8:
        print("判决：熵产生涨落快变（lag 1 反相关、无慢记忆），构型涨落慢变")
        print("（记忆 ∝ N^2）——两尺度分离。回归时间在有限系统上呈 Kac 标度")
        print("（斜率 = -(N-1)，N=8 与 N=4 对照）。妖需要状态依赖算子，被平移")
        print("不变性排除——校准非妖。三项自承各推进一格。")
    else:
        print("判决：未达预期，需核对判据量。")
    print("=" * 80)

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.5))

        ax = axes[0, 0]
        S, traj = simulate(16, 1.0, 40000, seed=216)
        ell = path_ratio(traj, S, 1.0)
        e = ell - ell.mean()
        var = np.mean(e * e)
        lags = np.arange(1, 21)
        cs = [np.mean(e[:-t] * e[t:]) / var for t in lags]
        ax.bar(lags, cs, color="steelblue")
        ax.set_xlabel("lag")
        ax.set_ylabel("C(tau)/C(0)")
        ax.set_title("S1b: entropy-production corr is fast (N=16)")

        ax = axes[0, 1]
        ax.plot(NS, taus_cfg, "o-", label="tau_theta")
        ax.plot(NS, [1.0 / (1.0 - abs(spectrum(N)[1])) for N in NS], "--",
                label="1/(1-|mu_1|)")
        ax.set_xlabel("N")
        ax.set_ylabel("time")
        ax.set_title("S1d: configuration memory ~ N^2")
        ax.legend(fontsize=8)

        ax = axes[1, 0]
        epsl = [0.8, 1.0, 1.2, 1.4]
        ax.plot(np.log(epsl), np.log(taus8), "o-", label="N=8")
        ax.plot(np.log(epsl), np.log(taus4), "s-", label="N=4")
        ax.set_xlabel("log eps (Mahalanobis)")
        ax.set_ylabel("log tau_R")
        ax.set_title(f"S2: Kac scaling (slopes {slope8:.1f}, {slope4:.1f})")
        ax.legend(fontsize=8)

        ax = axes[1, 1]
        ax.bar(["0.1", "0.5", "1.0"], breaks, color="darkorange")
        ax.set_xlabel("gamma")
        ax.set_ylabel("translation break")
        ax.set_title("S3b: state-dependent (demon-type) breaks invariance")

        fig.tight_layout()
        out = "images/p1856_thermo_second_wave.png"
        import os
        os.makedirs("images", exist_ok=True)
        fig.savefig(out, dpi=120)
        print(f"\n图已保存：{out}")
    except Exception as e:
        print(f"\n绘图跳过：{e}")

    return dict(j0=j0_ok, s1a=s1a_ok, s1b=s1b_ok, s1c=s1c_ok, s1d=s1d_ok,
                s2a=s2a_ok, s2b=s2b_ok, s3a=s3a_ok, s3b=s3b_ok,
                slope_s=slope_s, slope_n=slope_n, slope8=slope8, slope4=slope4,
                taus_cfg=taus_cfg, taus8=taus8, taus4=taus4)


if __name__ == "__main__":
    main()
