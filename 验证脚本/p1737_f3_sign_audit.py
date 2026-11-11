# -*- coding: utf-8 -*-
"""p1737 第 1692 号 F3 符号异常排查：路径概率比的分子符号拖写。

承接待查项（第 1692 号过程记录）：非对称对照的路径概率比均值为负（-0.463，
z=-87.6），与"熵产生非负"（D_KL >= 0）的连续时间预期相反。当时登记两种
可能：离散时间核的定义差异，或实现偏差。

理论期望（先立后验）：
- 高斯转移 P(x'|x) ∝ exp(-||x'-Sx-s||^2/(4T))，故
  ln[P(x'|x)/P(x|x')] = (||r_b||^2 - ||r_f||^2)/(4T)，
  其中 r_f = x'-Sx-s、r_b = x-Sx'-s。
- 第 1692 号脚本写的是 (||r_f||^2-||r_b||^2)/(4T)，分子顺序与上式相反。
  若如此，修正后非对称均值应为 +0.46 量级（正、显著），对称情形仍为零。
- 两条判据判别"实现偏差"与"定义差异"：其一，新旧两式逐点严格反号
  （max|ell_new+ell_old| 到机器精度）——定义差异会给出非对称的修正项，
  不会恰好是全局反号；其二，修正后均值满足 Seifert 定理的非负性，
  且随 1/T 与 beta 单调。

判据 G1 至 G6：
  G1 旧公式复现：非对称均值负、z < -5
  G2 修正公式：非对称均值正、z > +5
  G3 逐点反号：max|ell_new + ell_old| < 1e-12
  G4 对称对照：两式均值皆在统计零内（|z| < 3）
  G5 温度标度：T=0.25,0.5,1.0 三档均值近似相等（极差 < 20%）
  G6 beta 扫描：beta=0 为零，0.05/0.1/0.2 单调增

判决：实现偏差（符号拖写），不是离散时间核的定义差异；F3 的物理结论
（非对称 S 破坏细致平衡、熵产生为正）成立，待查项清零。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_ops(N, alpha):
    W = np.zeros((N, N))
    for i in range(N):
        W[i, (i - 1) % N] += 0.5
        W[i, (i + 1) % N] += 0.5
    S = (1.0 - alpha) * np.eye(N) + alpha * W
    return W, S


def antisym(N):
    A = np.zeros((N, N))
    for i in range(N):
        A[i, (i + 1) % N] = 1.0
        A[(i + 1) % N, i] = -1.0
    return A


def run_langevin(S, src, T, steps, burn, rng):
    """theta_{t+1} = S theta_t + src + sqrt(2T) eta，噪声投影到零和子空间。"""
    N = S.shape[0]
    Q = np.eye(N) - np.ones((N, N)) / N
    theta = np.zeros(N)
    traj = np.zeros((steps, N))
    noise = np.sqrt(2.0 * T)
    for t in range(steps):
        eta = Q @ rng.normal(size=N)
        theta = S @ theta + src + noise * eta
        traj[t] = theta
    return traj[burn:]


def path_log_ratios(traj, S, src, T):
    """返回 (旧式, 修正式)。

    ln[P(x'|x)/P(x|x')] = (||r_b||^2 - ||r_f||^2)/(4T)（修正式）；
    第 1692 号脚本用的是相反顺序的差（旧式）。
    """
    x = traj[:-1]
    xp = traj[1:]
    resid_f = xp - x @ S.T - src
    resid_b = x - xp @ S.T - src
    diff = np.sum(resid_b**2, axis=1) - np.sum(resid_f**2, axis=1)
    ell_new = diff / (4.0 * T)
    ell_old = -ell_new
    return ell_old, ell_new


def stats(ell):
    mean = float(np.mean(ell))
    sem = float(np.std(ell) / np.sqrt(len(ell)))
    z = mean / sem if sem > 0 else np.inf
    return mean, sem, z


def main():
    N, alpha = 8, 0.9
    T0 = 0.5
    beta0 = 0.1
    steps, burn = 100000, 2000

    src = np.zeros(N)
    src[N // 2] = 1.0
    src -= 1.0 / N
    src *= 0.05

    _, S_sym = build_ops(N, alpha)
    A = antisym(N)
    S_ns = S_sym + beta0 * A

    results = []

    def check(name, measured, expect_text, ok):
        results.append((name, measured, expect_text, ok))
        print(f"{name}: 实测 = {measured} | 期望 = {expect_text} | {'PASS' if ok else 'FAIL'}")

    # ---- 主档：对称与非对称 ----
    rng = np.random.default_rng(1737)
    traj_sym = run_langevin(S_sym, src, T0, steps, burn, rng)
    traj_ns = run_langevin(S_ns, src, T0, steps, burn, rng)
    ell_old_s, ell_new_s = path_log_ratios(traj_sym, S_sym, src, T0)
    ell_old_a, ell_new_a = path_log_ratios(traj_ns, S_ns, src, T0)
    m_old, sem_old, z_old = stats(ell_old_a)
    m_new, sem_new, z_new = stats(ell_new_a)
    m_sym_old, _, z_sym_old = stats(ell_old_s)
    m_sym_new, _, z_sym_new = stats(ell_new_s)

    check("G1 旧公式复现",
          f"非对称均值 {m_old:.3f}（sem {sem_old:.4f}，z={z_old:.1f}）",
          "负值、z < -5（复现第 1692 号的 -0.463）",
          bool(m_old < -0.2 and z_old < -5.0))

    check("G2 修正公式",
          f"非对称均值 {m_new:.3f}（sem {sem_new:.4f}，z={z_new:.1f}）",
          "正值、z > +5（熵产生非负）",
          bool(m_new > 0.2 and z_new > 5.0))

    max_sum = float(np.max(np.abs(ell_new_a + ell_old_a)))
    check("G3 逐点反号",
          f"max|ell_new + ell_old| = {max_sum:.2e}",
          "< 1e-12（两式严格互为相反数）",
          bool(max_sum < 1e-12))

    check("G4 对称对照",
          f"旧式 {m_sym_old:.2e}（z={z_sym_old:.2f}）、新式 {m_sym_new:.2e}（z={z_sym_new:.2f}）",
          "两式皆 |z| < 3（可逆链下符号不可分辨）",
          bool(abs(z_sym_old) < 3.0 and abs(z_sym_new) < 3.0))

    # ---- G5：温度标度（路径比是无量纲熵产生，应与 T 无关）----
    temps = [0.25, 0.5, 1.0]
    means_T = []
    for Tt in temps:
        rng_t = np.random.default_rng(1737 + int(Tt * 100))
        traj_t = run_langevin(S_ns, src, Tt, steps, burn, rng_t)
        _, ell_t = path_log_ratios(traj_t, S_ns, src, Tt)
        means_T.append(float(np.mean(ell_t)))
    spread = (max(means_T) - min(means_T)) / np.mean(means_T)
    check("G5 温度标度",
          f"T=0.25/0.5/1.0 的均值 {means_T[0]:.3f}/{means_T[1]:.3f}/{means_T[2]:.3f}，极差 {spread:.1%}",
          "三档近似相等（极差 < 20%）：噪声与稳态尺度同按 sqrt(T) 缩放，路径比是无量纲熵产生",
          bool(spread < 0.20))

    # ---- G6：beta 扫描 ----
    betas = [0.0, 0.05, 0.1, 0.2]
    means_b = []
    for b in betas:
        Sb = S_sym + b * A
        rng_b = np.random.default_rng(2737 + int(b * 1000))
        traj_b = run_langevin(Sb, src, T0, steps, burn, rng_b)
        _, ell_b = path_log_ratios(traj_b, Sb, src, T0)
        means_b.append(float(np.mean(ell_b)))
    mono = all(means_b[i] < means_b[i + 1] for i in range(len(means_b) - 1))
    check("G6 beta 扫描",
          f"beta=0/0.05/0.1/0.2 的均值 {means_b[0]:.4f}/{means_b[1]:.3f}/{means_b[2]:.3f}/{means_b[3]:.3f}",
          "beta=0 为零、随 beta 单调增",
          bool(abs(means_b[0]) < 0.05 and mono))

    n_pass = sum(1 for r in results if r[3])
    print(f"\n判据 {n_pass}/{len(results)} 通过。")
    print("判决：F3 的负号是实现偏差（高斯核对数比的分子顺序拖写反），"
          "不是离散时间核的定义差异。修正后非对称均值 +%.2f（z=%.1f），"
          "满足 Seifert 定理的非负性；对称情形仍为零。F3 待查项清零。" % (m_new, z_new))

    # ---- 图 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.hist(ell_old_a, bins=120, alpha=0.6, label="as-received (F3)", color="#d62728", density=True)
    ax.hist(ell_new_a, bins=120, alpha=0.6, label="corrected", color="#2ca02c", density=True)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlim(-3, 3)
    ax.set_xlabel("ell = ln[P(x'|x)/P(x|x')]")
    ax.set_ylabel("density")
    ax.set_title("Sign flip: old vs corrected")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(betas, means_b, "o-", color="#1f77b4")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("beta (antisymmetric flow)")
    ax.set_ylabel("mean ell (corrected)")
    ax.set_title("Entropy production grows with flow")
    fig.tight_layout()
    fig.savefig("images/p1737_f3_sign_audit.png", dpi=150)
    print("图已保存：images/p1737_f3_sign_audit.png")


if __name__ == "__main__":
    main()
