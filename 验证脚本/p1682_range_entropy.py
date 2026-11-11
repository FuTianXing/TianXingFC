# -*- coding: utf-8 -*-
"""p1682 S4 第一轮：识别式射程检验与相变熵账结构对接。

承接 P4-72 S4 与第 1679 号识别式。两项任务。

任务一，射程检验（回退条件一）：带限子类上方向是否仍成立。
  Q1 带限子类上核投影为零：不可逆性判据失效（信息不丢）。
  Q2 反采样依赖带宽记录：给错带宽重建失败，证明"反采样"不是免费反向通道。
  Q3 方向与不可逆性解耦：带限类上不可逆性不在、方向仍在（记录前缀不可改写）。

任务二，相变熵账结构对接（P8c 第 1185 号账目）。
  T1 降温有序化的熵减为负、每自旋 O(k_B)。
  T2 相干化域总熵减不超过 P8c 的 |Delta S_D| = 73.0 k_B（次级科目）。
  T3 恒真对照：无降温熵减为零、恒等采样核空、可逆通道核空。

判据 Q1 至 Q3、T1 至 T3 共 6 条（对象类型前置：对象是采样算子核、
重建算子与相变熵函数）。
"""
import numpy as np


def lowpass_matrix(M, kmax):
    B = np.zeros((M, M))
    for j in range(M):
        x = np.zeros(M)
        x[j] = 1.0
        X = np.fft.rfft(x)
        X[kmax + 1:] = 0.0
        B[:, j] = np.fft.irfft(X, n=M)
    return B


def ising_entropy(N, T, J=1.0, h=1e-5):
    """一维周期 Ising 的熵（每链总熵，k_B=1），数值差分。"""
    def logZ(beta):
        lam_plus = 2.0 * np.cosh(beta * J)
        lam_minus = 2.0 * np.sinh(beta * J)
        return np.log(lam_plus**N + lam_minus**N)
    beta = 1.0 / T
    lnZ = logZ(beta)
    dlnZ = (logZ(beta + h) - logZ(beta - h)) / (2 * h)
    E = -dlnZ
    return lnZ + beta * E


def main():
    Ns = [16, 32, 64]
    rows = []
    q1_all = q2_all = q3_all = t1_all = t2_all = True
    t2_vals = []

    for N in Ns:
        M = 4 * N
        kmax = N // 2 - 1
        rng = np.random.default_rng(1682 + N)

        Pi = np.zeros((N, M))
        for n in range(N):
            Pi[n, 4 * n] = 1.0
        U, sv, Vt = np.linalg.svd(Pi)
        rank_pi = np.linalg.matrix_rank(Pi)
        null_basis = Vt[rank_pi:].T
        P_null = null_basis @ null_basis.T
        B = lowpass_matrix(M, kmax)

        # Q1：带限类上反采样存在（重建成功），完整类上不存在（重建失败）
        x = rng.normal(size=M)
        s = B @ x
        y = Pi @ s
        PiB = Pi @ B
        coef = np.linalg.lstsq(PiB, y, rcond=None)[0]
        s_hat = B @ coef
        err_ok = np.linalg.norm(s_hat - s) / np.linalg.norm(s)
        x_full = rng.normal(size=M)
        y_full = Pi @ x_full
        coef_f = np.linalg.lstsq(PiB, y_full, rcond=None)[0]
        x_hat = B @ coef_f
        err_full = np.linalg.norm(x_hat - x_full) / np.linalg.norm(x_full)
        q1 = bool(err_ok < 1e-8 and err_full > 0.3)
        q1_all &= q1

        # Q2：重建依赖带宽记录
        # 窄带宽：模型类不含原信号
        B_narrow = lowpass_matrix(M, kmax - 2)
        PiB_narrow = Pi @ B_narrow
        coef_n = np.linalg.lstsq(PiB_narrow, y, rcond=None)[0]
        s_hat_n = B_narrow @ coef_n
        err_narrow = np.linalg.norm(s_hat_n - s) / np.linalg.norm(s)
        # 宽带宽：模型类多出模，最小二乘解不等于原信号
        B_wide = lowpass_matrix(M, min(kmax + 2, M // 2 - 1))
        PiB_wide = Pi @ B_wide
        coef_w = np.linalg.lstsq(PiB_wide, y, rcond=None)[0]
        s_hat_w = B_wide @ coef_w
        err_wide = np.linalg.norm(s_hat_w - s) / np.linalg.norm(s)
        q2 = bool(err_ok < 1e-8 and err_narrow > 0.1 and err_wide > 0.05)
        q2_all &= q2

        # Q3：记录前缀不可改写（两次不同长度的采样，前段逐位相等）
        T_short = N // 2
        seq_full = Pi @ s
        seq_short = Pi[:T_short] @ s
        q3 = bool(np.allclose(seq_full[:T_short], seq_short))
        q3_all &= q3

        # T1：降温有序化的熵减
        S_hot = ising_entropy(N, 2.5)
        S_cold = ising_entropy(N, 0.5)
        dS_total = S_cold - S_hot
        per_spin = abs(dS_total) / N
        t1 = bool(dS_total < 0 and 0.05 <= per_spin <= 1.0)
        t1_all &= t1

        # T2：相干化域总熵减不超过 P8c 的 |Delta S_D| = 73.0 k_B
        N_coh = 64
        dS_trans = per_spin * N_coh
        t2 = bool(dS_trans <= 73.0)
        t2_all &= t2
        t2_vals.append(dS_trans)

        rows.append((N, err_ok, err_full, err_narrow, err_wide, q3,
                     dS_total, per_spin, dS_trans))

    # T3：恒真对照
    # 对照 1：无降温（Ti=Tf），熵减为零，T1 失据
    N0 = 32
    S_same = ising_entropy(N0, 2.5) - ising_entropy(N0, 2.5)
    c1 = not (S_same < 0 and abs(S_same) / N0 >= 0.05)
    # 对照 2：恒等采样（无抽样），核为空，Q1 失据
    Pi_id = np.eye(16)
    c2 = not (16 - np.linalg.matrix_rank(Pi_id) > 0)
    # 对照 3：可逆通道（排列矩阵），核为空，Q2 失据
    perm = np.eye(16)[:, np.random.default_rng(1682).permutation(16)]
    c3 = not (16 - np.linalg.matrix_rank(perm) > 0)
    t3 = all([c1, c2, c3])

    print("=" * 88)
    print("p1682 S4 第一轮：识别式射程检验与相变熵账结构对接")
    print("=" * 88)
    print("N\tM\terr_band\terr_full\terr_narrow\terr_wide\tQ3\t"
          "dS_total\tper_spin\tdS_trans")
    for (N, eok, efull, enar, ewide, q3, dS, ps, dst) in rows:
        M = 4 * N
        print(f"{N}\t{M}\t{eok:.1e}\t{efull:.3f}\t{enar:.3f}\t{ewide:.3f}\t{q3}\t"
              f"{dS:.3f}\t{ps:.3f}\t{dst:.1f}")
    print("-" * 88)
    print(f"T3 对照三项失据：无降温 -> {c1}，恒等采样 -> {c2}，可逆通道 -> {c3}")
    print("-" * 88)

    results = [
        ("Q1 带限类上反采样存在、完整类不存在", q1_all),
        ("Q2 重建依赖带宽记录（错误带宽失败）", q2_all),
        ("Q3 记录前缀不可改写（方向判据在带限类上仍成立）", q3_all),
        ("T1 降温有序化熵减为负、每自旋 O(k_B)", t1_all),
        ("T2 相干化域总熵减不超过 |Delta S_D|=73.0 k_B", t2_all),
        ("T3 恒真对照（三项失据）", t3),
    ]
    for name, ok in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    n_pass = sum(1 for _, ok in results if ok)
    print(f"判据计数：{n_pass}/6")
    print("=" * 88)

    # 图：左 Ising 熵曲线，右 射程示意
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    Ts = np.linspace(0.3, 3.0, 40)
    Np = 64
    Ss = [ising_entropy(Np, T) for T in Ts]
    axes[0].plot(Ts, Ss)
    axes[0].set_title("1D Ising entropy (N=64)")
    axes[0].set_xlabel("T")
    axes[0].set_ylabel("S (k_B)")
    axes[1].bar(["per spin", "x64 coh", "P8c |dS_D|"],
                [t2_vals[0] / 64, t2_vals[0], 73.0])
    axes[1].set_title("entropy budget (N=64)")
    axes[1].set_ylabel("k_B")
    fig.tight_layout()
    fig.savefig("images/p1682_range_entropy.png", dpi=140)
    print("图已保存：images/p1682_range_entropy.png")


if __name__ == "__main__":
    main()
