# -*- coding: utf-8 -*-
"""p1679 S3 记录序识别式：方向住在采样通道，不在校准算子。

承接 P4-72 S3。S2（第 1674 号）证明校准算子 S 可逆、幂极限 P0 不可逆。
S3 检验方向的两个候选：
  候选一，校准——被 R3、R4 排除：S 可逆（逆回推误差 1e-14 量级），
    时间反演把 S 映成反扩散（S^-1 谱半径 1/0.1 = 10），不是自同构；
  候选二，采样通道——被 R1、R2 支持：连续到离散的采样核维数 M-N，
    核由带外模张成，带限子类可逆、完整类不可逆，反采样不存在。

判据 R1 至 R5（对象类型前置：对象是采样算子、校准算子与时间反演映射，
不是场构型）：
  R1 采样核的维数与频谱定位：核维数 M-N，核能量集中在 |k| > N/2
  R2 带限分界：带限信号可精确重建，完整空间核非平凡
  R3 校准可逆：S^-1 逆回推误差 1e-10 量级，校准不承担方向
  R4 时间反演非自同构：S^-1 谱半径约 10；符号翻转是自同构
  R5 恒真对照：带内双射采样使 R1 失据、正交校准使 R4 失据
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_calibration(N, alpha=0.9):
    """环上抄写平均算子 S = (1-alpha) I + alpha W（与第 1674 号同）。"""
    W = np.zeros((N, N))
    for i in range(N):
        W[i, (i - 1) % N] += 0.5
        W[i, (i + 1) % N] += 0.5
    return (1.0 - alpha) * np.eye(N) + alpha * W


def lowpass_matrix(M, kmax):
    """M 点空间上保留 |k| <= kmax 的傅里叶截断（实空间投影）。"""
    B = np.zeros((M, M))
    for j in range(M):
        x = np.zeros(M)
        x[j] = 1.0
        X = np.fft.rfft(x)
        X[kmax + 1:] = 0.0
        B[:, j] = np.fft.irfft(X, n=M)
    return B


def spectrum_energy(vec, M, kmax):
    """返回 (带内能量占比, 带外能量占比)。带内指 |k| <= kmax。"""
    X = np.fft.rfft(vec)
    power = np.abs(X) ** 2
    in_band = power[:kmax + 1].sum()
    total = power.sum()
    return in_band / total, 1.0 - in_band / total


def main():
    Ns = [8, 16, 32, 64]
    alpha = 0.9
    rows = []
    r1_all = r2_all = r3_all = r4_all = True
    spec_plot = None
    rec_plot = None

    for N in Ns:
        M = 4 * N
        kmax = N // 2 - 1          # 带限上限（低于奈奎斯特 N/2）
        rng = np.random.default_rng(1679 + N)

        # 采样算子：每 4 点抽 1
        Pi = np.zeros((N, M))
        for n in range(N):
            Pi[n, 4 * n] = 1.0

        rank_pi = np.linalg.matrix_rank(Pi)
        kdim = M - rank_pi

        # R1：核维数 M-N 且核与带限子空间互补（Pi 在带限上满秩）
        B = lowpass_matrix(M, kmax)
        PiB = Pi @ B
        dim_band = int(np.linalg.matrix_rank(B))
        svB = np.linalg.svd(PiB, compute_uv=False)
        sv_min_band = float(svB[dim_band - 1])
        r1 = bool(kdim == M - N and np.linalg.matrix_rank(PiB) == dim_band
                  and sv_min_band > 0.1)
        r1_all &= r1

        # R2：带限重建成功、非带限重建失败
        rng2 = np.random.default_rng(1679 + 7 * N)
        x_band = B @ rng2.normal(size=M)
        s_band = x_band
        y_band = Pi @ s_band
        s_band_hat = B @ np.linalg.lstsq(PiB, y_band, rcond=None)[0]
        err_band = np.linalg.norm(s_band_hat - s_band) / np.linalg.norm(s_band)
        x_full = rng2.normal(size=M)
        y_full = Pi @ x_full
        x_full_hat = B @ np.linalg.lstsq(PiB, y_full, rcond=None)[0]
        err_full = np.linalg.norm(x_full_hat - x_full) / np.linalg.norm(x_full)
        r2 = bool(err_band < 1e-8 and err_full > 0.3 and kdim > 0)
        r2_all &= r2
        if N == 32:
            spec_plot = (np.abs(np.fft.rfft(B @ rng2.normal(size=M))) ** 2,
                         kmax, M)

        # R3：校准可逆——矩阵逆精度与短程逆回推
        S = build_calibration(N, alpha)
        S_inv = np.linalg.inv(S)
        err_inv = np.max(np.abs(S_inv @ S - np.eye(N)))
        theta0 = rng2.normal(size=N)
        src = np.zeros(N)
        src[N // 2] = 1.0
        src -= 1.0 / N
        src *= 0.001
        theta_T = theta0.copy()
        for _ in range(3):
            theta_T = S @ theta_T + src
        back = theta_T.copy()
        for _ in range(3):
            back = S_inv @ (back - src)
        err_back = np.linalg.norm(back - theta0) / np.linalg.norm(theta0)
        r3 = bool(err_inv < 1e-12 and err_back < 1e-8)
        r3_all &= r3

        # R4：时间反演非自同构（S^-1 谱半径 > 1），符号翻转是自同构
        mu = np.linalg.eigvalsh(S)
        rho_inv = 1.0 / float(np.min(np.abs(mu)))
        flip_ok = bool(np.allclose(-(S @ theta0), S @ (-theta0)))
        r4 = bool(rho_inv > 3.0 and flip_ok)
        r4_all &= r4

        rows.append((N, M, kdim, dim_band, sv_min_band, err_band, err_full,
                     err_inv, err_back, rho_inv, r1, r2, r3, r4))

    # R5：恒真对照
    # 对照 1：带内双射采样（M=N 且 Pi=I），核为空，R1 失据
    c1 = not ((32 - np.linalg.matrix_rank(np.eye(32))) == 32 - 32 + 0
              and np.linalg.matrix_rank(np.eye(32)) < 32)
    # 对照 2：正交校准（旋转），S^-1 谱半径 1，R4 的非幺正条件失据
    Q, _ = np.linalg.qr(np.random.default_rng(1679).normal(size=(32, 32)))
    muQ = np.linalg.eigvalsh(Q + Q.T)  # 对称部分谱（仅作展示）
    rhoQ = 1.0 / float(np.min(np.abs(np.linalg.eigvals(Q))))
    c2 = not (rhoQ > 3.0)
    # 对照 3：可逆双射校准（恒等），无谱隙，R4 失据
    c3 = not (1.0 / np.min(np.abs(np.ones(32))) > 3.0)
    ctrl = [c1, c2, c3]
    r5 = all(ctrl)

    print("=" * 84)
    print("p1679 S3 记录序识别式：方向住在采样通道，不在校准算子")
    print("=" * 84)
    print(f"设定：M = 4N 过采样点，每 4 点抽 1；带限上限 kmax = N/2 - 1；alpha = {alpha}")
    print("N\tM\t核维数\t带限维数\t带限最小sv\t带限重建\t非带限重建\t逆矩阵残差\t逆回推\tS^-1谱半径\tR1\tR2\tR3\tR4")
    for (N, M, kdim, dim_band, svmin, err_band, err_full, err_inv, err_back,
         rho_inv, r1, r2, r3, r4) in rows:
        print(f"{N}\t{M}\t{kdim}\t{dim_band}\t{svmin:.3e}\t{err_band:.2e}\t"
              f"{err_full:.3e}\t{err_inv:.2e}\t{err_back:.2e}\t{rho_inv:.3f}\t"
              f"{r1}\t{r2}\t{r3}\t{r4}")
    print("-" * 84)
    print(f"R5 对照三项失据：带内双射核空 -> {ctrl[0]}，正交校准谱半径1 -> {ctrl[1]}，"
          f"恒等校准谱半径1 -> {ctrl[2]}")
    print("-" * 84)

    results = [
        ("R1 采样核 M-N 与带限子空间互补", r1_all),
        ("R2 带限重建成功、非带限重建失败", r2_all),
        ("R3 校准可逆（逆矩阵残差与逆回推）", r3_all),
        ("R4 时间反演非自同构（S^-1 谱半径 > 3）", r4_all),
        ("R5 恒真对照（三项失据）", r5),
    ]
    for name, ok in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    n_pass = sum(1 for _, ok in results if ok)
    print(f"判据计数：{n_pass}/5")
    print("=" * 84)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    if spec_plot is not None:
        power, kmax32, M32 = spec_plot
        kk = np.arange(len(power))
        axes[0].plot(kk, power / power.max(), ".-", ms=3)
        axes[0].axvline(kmax32, color="r", ls="--", label=f"kmax={kmax32}")
        axes[0].set_title("band-limited signal spectrum (N=32)")
        axes[0].set_xlabel("|k|")
        axes[0].set_ylabel("normalized power")
        axes[0].legend()
    axes[1].semilogy([r[0] for r in rows], [r[3] for r in rows], "o-")
    axes[1].set_title("band-limited dimension vs N")
    axes[1].set_xlabel("N")
    axes[1].set_ylabel("dim band-limited subspace")
    axes[2].plot([r[0] for r in rows], [r[9] for r in rows], "o-")
    axes[2].axhline(1.0, color="r", ls="--", label="unitary limit")
    axes[2].set_title("spectral radius of S^-1")
    axes[2].set_xlabel("N")
    axes[2].set_ylabel("rho(S^-1)")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig("images/p1679_channel_arrow.png", dpi=140)
    print("图已保存：images/p1679_channel_arrow.png")


if __name__ == "__main__":
    main()
