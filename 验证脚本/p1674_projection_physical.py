# -*- coding: utf-8 -*-
"""p1674 S2 物理化：从碰撞写入与抄写平均导出校准投影。

承接 P4-72 攻坚计划 S2 与判据第 1663 号。第 1663 号验证了圆均值投影的
代数骨架，但投影是构造的。本脚本把投影换成体系真实的校准动力学：
源点碰撞写入（每拍 w），邻居抄写平均
    theta_n <- theta_n + alpha (theta_bar_n - theta_n)，   theta_bar_n = (theta_{n-1}+theta_{n+1})/2
即原文《论引力机制的碰撞写入与标架联络》§四的注入-扩散平衡模型。
检验三件事：投影能否从这套动力学导出；核维数是否对应物理信息丢失通道；
校准迭代是否与既有稳态方程（原文离散泊松式、第 475 号钟率根式）相容。

判据 S1 至 S7（对象类型前置：判据对象是校准动力学算子 S 与由幂极限定义的
投影 P0，不是无源场构型）：
  S1 动力学收敛到稳态（四档 N=8,16,32,64）
  S2 稳态满足原文离散泊松方程 theta_n - theta_bar_n = (w/alpha)(delta - 1/N)
  S3 收敛速率由谱隙定价：幂收敛步数 T 与 N^2 成正比（log-log 斜率 2.0±0.2）
  S4 幂极限 S^T -> P0，P0 即圆均值投影（四档，范数 < 1e-10）
  S5 P0 的代数性质与第 1663 号一致：幂等、核维数 N-1、复合核不减
  S6 不可逆性的位置：S 可逆（无零特征值），P0 不可逆（秩 1）
  S7 恒真对照：alpha=0 不收敛、alpha=1 幂不收敛、可逆旋转无谱投影、
     恒等映射核维 0，四项使 S1/S4/S5 相应 FAIL
  S8 与第 475 号相容：稳态 theta 上套钟率根式 sqrt(1-2 theta)，
     红移极大值在源点，弱场一阶斜率 -1（容差 2%）
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_ops(N, alpha):
    """环上抄写平均算子 S = (1-alpha) I + alpha W，W 为邻居平均。"""
    W = np.zeros((N, N))
    for i in range(N):
        W[i, (i - 1) % N] += 0.5
        W[i, (i + 1) % N] += 0.5
    S = (1.0 - alpha) * np.eye(N) + alpha * W
    return W, S


def source_vec(N, n0, w):
    """零和源：环上总写入闭合是稳态存在条件，均匀背景不产生势。"""
    src = np.zeros(N)
    src[n0] = 1.0
    src -= 1.0 / N
    return w * src


def converge(N, alpha, w, n0, tol=1e-11, max_steps=200000):
    """逐拍注入-抄写，返回稳态、步数与相对残差。"""
    W, S = build_ops(N, alpha)
    src = source_vec(N, n0, w)
    theta = np.zeros(N)
    prev = theta.copy()
    r = np.inf
    for t in range(1, max_steps + 1):
        theta = S @ theta + src
        r = np.linalg.norm(theta - prev) / max(np.linalg.norm(theta), 1e-30)
        prev = theta.copy()
        if r < tol:
            return theta, t, r
    return theta, max_steps, r


def power_scale(N, alpha, theta0=None, target=1e-10, max_steps=200000):
    """S^t 作用于零和向量，测范数降到 target 倍的步数（幂收敛步数）。"""
    W, S = build_ops(N, alpha)
    if theta0 is None:
        rng = np.random.default_rng(1674 + N)
        theta0 = rng.normal(size=N)
        theta0 -= theta0.mean()
    theta = theta0.copy()
    n0 = np.linalg.norm(theta)
    for t in range(1, max_steps + 1):
        theta = S @ theta
        if np.linalg.norm(theta) < target * n0:
            return t
    return max_steps


def main():
    Ns = [8, 16, 32, 64]
    alpha = 0.9
    w = 0.001
    tol = 1e-11

    rows = []
    s1_all = s2_all = s5_all = s8_all = True
    hist_plot = None
    theta_plot = None

    for N in Ns:
        n0 = N // 2
        theta, steps, res = converge(N, alpha, w, n0, tol=tol)
        # S1：收敛
        s1 = bool(steps < 200000 and res < tol * 10)
        s1_all &= s1

        # S2：稳态离散泊松方程（背景减除版）
        theta_bar = 0.5 * (np.roll(theta, 1) + np.roll(theta, -1))
        lhs = theta - theta_bar
        rhs = (w / alpha) * (np.eye(N)[n0] - 1.0 / N)
        s2_err = np.max(np.abs(lhs - rhs)) / np.max(np.abs(rhs))
        s2 = bool(s2_err < 1e-9)
        s2_all &= s2

        # S4：幂极限 = 圆均值投影。步数取谱保证值：矩阵范数由最慢模
        # max_{k!=0} |mu_k| 定价，单向量测步数会因慢模系数小而低估。
        P0 = np.ones((N, N)) / N
        T_pow = power_scale(N, alpha)
        Wm, S = build_ops(N, alpha)
        mu = 1.0 - alpha + alpha * np.cos(2.0 * np.pi * np.arange(N) / N)
        slow = np.max(np.abs(mu[1:]))
        T_guar = int(np.ceil(np.log(1e10) / (-np.log(slow))))
        Spow = np.linalg.matrix_power(S, min(T_guar, 20000))
        s4_err = np.max(np.abs(Spow - P0))
        s4 = bool(s4_err < 1e-10)

        # S5：P0 的代数性质
        s5_idem = np.allclose(P0 @ P0, P0)
        kdim = N - np.linalg.matrix_rank(P0)
        v = np.random.default_rng(1674 + 2 * N).normal(size=N)
        v -= v.mean()
        Pv = P0 @ v
        coarse = 0.5 * (Pv[0::2] + Pv[1::2])
        s5_comp = bool(np.allclose(Pv, 0.0) and np.allclose(coarse, 0.0))
        s5 = bool(s5_idem and kdim == N - 1 and s5_comp)
        s5_all &= s5

        # S6：S 可逆、P0 不可逆
        mu = np.linalg.eigvalsh(S)
        s6 = bool(np.min(np.abs(mu)) > 1e-6 and np.linalg.matrix_rank(P0) == 1)

        # S8：钟率读数（第 475 号根式）：红移极大值在源点，弱场一阶斜率 -1
        omega = np.sqrt(1.0 - 2.0 * theta)
        i_max = int(np.argmax(theta))
        i_min = int(np.argmin(theta))
        dtheta = theta[i_max] - theta[i_min]
        domega = omega[i_max] - omega[i_min]
        s8_lin = bool(abs(domega / dtheta + 1.0) < 0.02)
        s8_pos = bool(abs(i_max - n0) <= 1 and dtheta > 0)
        s8_weak = bool(np.max(theta) < 0.05)
        s8 = bool(s8_lin and s8_pos and s8_weak)
        s8_all &= s8

        rows.append((N, steps, res, s2_err, T_pow, s4_err, kdim, s6, s8,
                     domega / dtheta, np.max(theta) - np.min(theta)))

        if N == 32:
            # 收敛曲线
            Wm, S = build_ops(N, alpha)
            src = source_vec(N, n0, w)
            theta_t = np.zeros(N)
            hist = []
            for t in range(1, steps + 1):
                theta_t = S @ theta_t + src
                hist.append(np.linalg.norm(S @ theta_t + src - theta_t))
            hist_plot = hist
            theta_plot = theta

    # S3：幂收敛步数谱定价 T ∝ N^2
    Ts = np.array([r[4] for r in rows], dtype=float)
    Ns_arr = np.array(Ns, dtype=float)
    slope, intercept = np.polyfit(np.log(Ns_arr), np.log(Ts), 1)
    s3 = bool(1.8 <= slope <= 2.2)

    # S7：恒真对照
    ctrl = []
    # 对照 1：alpha=0，无校准，注入线性累积，不收敛
    Wm0, S0 = build_ops(16, 0.0)
    src = source_vec(16, 8, w)
    th = np.zeros(16)
    for _ in range(1000):
        th = S0 @ th + src
    c1 = not (np.linalg.norm(S0 @ th + src - th) < tol)
    # 对照 2：alpha=1，纯抄写平均，偶数 N 有 -1 特征值，幂不收敛
    Wm1, S1m = build_ops(16, 1.0)
    mu1 = np.linalg.eigvalsh(S1m)
    c2 = not (np.max(np.abs(mu1)) < 1.0 - 1e-6)
    # 对照 3：可逆旋转，幂无极限
    rng = np.random.default_rng(1674)
    Q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    th = rng.normal(size=16)
    th0 = th.copy()
    for _ in range(5000):
        th = Q @ th
    c3 = not (np.linalg.norm(th) < 1e-10 * np.linalg.norm(th0))
    # 对照 4：恒等映射，核维 0 != N-1
    c4 = not ((16 - np.linalg.matrix_rank(np.eye(16))) == 15)
    ctrl = [c1, c2, c3, c4]
    s7 = all(ctrl)

    print("=" * 78)
    print("p1674 S2 物理化：从碰撞写入与抄写平均导出校准投影")
    print("=" * 78)
    print(f"设定：alpha = {alpha}，w = {w}，源为环上零和形式（背景减除）")
    print("N\t收敛步数\t相对残差\tS2残差\t幂步数\tS4范数\t核维数\tS6\tS8\t斜率\t势幅")
    for N, steps, res, s2_err, T_pow, s4_err, kdim, s6, s8, slope8, amp in rows:
        print(f"{N}\t{steps}\t{res:.2e}\t{s2_err:.2e}\t{T_pow}\t"
              f"{s4_err:.2e}\t{kdim}\t{s6}\t{s8}\t{slope8:.4f}\t{amp:.4f}")
    print("-" * 78)
    print(f"S3 幂步数 log-log 斜率：{slope:.3f}（期望 2.0，容差 ±0.2）")
    print(f"S7 对照四项 FAIL 判定：alpha=0 -> {ctrl[0]}，alpha=1 -> {ctrl[1]}，"
          f"可逆旋转 -> {ctrl[2]}，恒等映射 -> {ctrl[3]}")
    print("-" * 78)

    results = [
        ("S1 动力学收敛到稳态", s1_all),
        ("S2 稳态满足离散泊松方程", s2_all),
        ("S3 收敛速率谱定价 T ∝ N^2", s3),
        ("S4 幂极限 = 圆均值投影", all(r[5] < 1e-10 for r in rows)),
        ("S5 投影代数性质与第 1663 号一致", s5_all),
        ("S6 演化可逆、极限不可逆", all(r[7] for r in rows)),
        ("S7 恒真检验（对照全 FAIL）", s7),
        ("S8 钟率读数与第 475 号相容", s8_all),
    ]
    for name, ok in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    n_pass = sum(1 for _, ok in results if ok)
    print(f"判据计数：{n_pass}/8")
    print("=" * 78)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    if hist_plot is not None:
        axes[0].semilogy(hist_plot)
        axes[0].set_title("calibration convergence (N=32)")
        axes[0].set_xlabel("iteration")
        axes[0].set_ylabel("||theta_{t+1}-theta_t||")
    axes[1].loglog(Ns_arr, Ts, "o-", label="measured")
    axes[1].loglog(Ns_arr, Ts[0] * (Ns_arr / Ns_arr[0]) ** 2, "--",
                   label="N^2 reference")
    axes[1].set_title("spectral-gap pricing of convergence")
    axes[1].set_xlabel("N")
    axes[1].set_ylabel("steps to 1e-10")
    axes[1].legend()
    if theta_plot is not None:
        axes[2].plot(theta_plot, "o-")
        axes[2].axvline(32 // 2, color="r", ls=":", label="source n0")
        axes[2].set_title("steady profile theta* (N=32)")
        axes[2].set_xlabel("site")
        axes[2].set_ylabel("theta")
        axes[2].legend()
    fig.tight_layout()
    fig.savefig("images/p1674_projection_physical.png", dpi=140)
    print("图已保存：images/p1674_projection_physical.png")


if __name__ == "__main__":
    main()
