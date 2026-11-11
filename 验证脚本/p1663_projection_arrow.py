# -*- coding: utf-8 -*-
"""p1663 时间箭头投影起源首轮：投影核维数、幂等性与复合不可逆性。

判据 J1 至 J5（对象类型前置：判据对象是投影算子及其核，不是物理态）：
  J1 投影幂等且非可逆（对照：恒等映射，幂等但可逆，应 FAIL）
  J2 核维数为 N-1，信息丢失率 (N-1)/N（对照：可逆旋转，核维 0，应 FAIL）
  J3 幂等一步饱和；交替投影几何收敛（对照：正交迭代无吸引不动点，应 FAIL）
  J4 与采样投影复合后核不减（对照：可逆旋转，核平凡，应 FAIL）
  J5 恒真检验总档：四组对照使 J1 至 J4 全部 FAIL，证明判据有区分力
档位：N = 8, 16, 32, 64 四档扫描。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def p_mean(a):
    """圆均值的实数版：投影到全局对齐约束流形 M = {a_i 全相等}。"""
    return np.full_like(a, a.mean())


def alt_project(a, n_iter=2000, tol=1e-10):
    """交替投影 P_A P_B：A = {sum(a)=0}，B = {a[0]=0}。

    收敛判据取相邻迭代差，不取范数本身：交中的点范数一般不为零。
    """
    x = a.copy()
    prev = x.copy()
    diffs = []
    for k in range(n_iter):
        x = x - x.mean()   # 投影到 A
        x[0] = 0.0         # 投影到 B
        d = np.linalg.norm(x - prev)
        diffs.append(d)
        if d < tol:
            return k + 1, diffs
        prev = x.copy()
    return n_iter, diffs


def main():
    Ns = [8, 16, 32, 64]
    rows = []
    j1_all = j2_all = j3_all = j4_all = True
    hist_plot = None

    for N in Ns:
        rng = np.random.default_rng(1663 + N)
        a = rng.normal(size=N)
        Pa = p_mean(a)
        PPa = p_mean(Pa)

        # 投影矩阵 M = 11^T / N
        M = np.ones((N, N)) / N
        rank = np.linalg.matrix_rank(M)
        kdim = N - rank

        j1 = bool(np.allclose(Pa, PPa) and kdim > 0)
        j2 = bool(kdim == N - 1)
        j1_all &= j1
        j2_all &= j2

        # J3：幂等一步饱和 + 交替投影几何收敛
        j3a = bool(np.allclose(Pa, PPa))
        n_alt, diffs = alt_project(rng.normal(size=N))
        j3b = bool(1 < n_alt < 2000 and diffs[-1] < 1e-8)
        j3 = j3a and j3b
        j3_all &= j3
        if N == 32:
            hist_plot = diffs

        # J4：核向量 v（sum=0）先被 P 投到 0，再过采样型粗粒化 pi
        v = rng.normal(size=N)
        v -= v.mean()
        Pv = p_mean(v)
        comp = np.round(Pv / 0.1) * 0.1   # pi：量化到 0.1 的粗粒化替身
        j4 = bool(np.allclose(Pv, 0.0) and np.allclose(comp, 0.0))
        j4_all &= j4

        rows.append((N, kdim, (N - 1) / N, j1, j3a, n_alt, j4))

    # J5：四组对照，均应在对应判据上 FAIL
    ctrl = []
    for N in Ns:
        rng = np.random.default_rng(1663 + N)
        # 对照 1：恒等映射，幂等但可逆 -> J1 的非可逆条件 FAIL
        ctrl_j1 = not (np.allclose(np.eye(N), np.eye(N)) and
                       (N - np.linalg.matrix_rank(np.eye(N))) > 0)
        # 对照 2：可逆旋转，核维 0 -> J2 的 N-1 FAIL
        Q, _ = np.linalg.qr(rng.normal(size=(N, N)))
        ctrl_j2 = not ((N - np.linalg.matrix_rank(Q)) == N - 1)
        # 对照 3：正交迭代无吸引不动点 -> J3 的收敛 FAIL
        x = rng.normal(size=N)
        n0 = np.linalg.norm(x)
        for _ in range(50):
            x = Q @ x
        ctrl_j3 = not (np.linalg.norm(x) < 1e-8 * n0)
        # 对照 4：可逆旋转核平凡 -> J4 的核不减 FAIL
        v = rng.normal(size=N)
        Qv = Q @ v
        ctrl_j4 = not (np.allclose(Qv, 0.0))
        ctrl.append((N, ctrl_j1, ctrl_j2, ctrl_j3, ctrl_j4))

    j5 = all(all(c[1:]) for c in ctrl)

    print("=" * 72)
    print("p1663 时间箭头投影起源首轮：投影核维数、幂等性与复合不可逆性")
    print("=" * 72)
    print("N\t核维数\t丢失率\tJ1\tJ3a\t交替步数\tJ4")
    for N, kdim, loss, j1, j3a, n_alt, j4 in rows:
        print(f"{N}\t{kdim}\t{loss:.3f}\t{j1}\t{j3a}\t{n_alt}\t{j4}")
    print("-" * 72)
    print("对照档（J5）：恒等映射 J1_FAIL、可逆旋转 J2_FAIL、正交迭代 J3_FAIL、"
          "可逆旋转 J4_FAIL")
    for N, c1, c2, c3, c4 in ctrl:
        print(f"N={N}: 对照FAIL={c1},{c2},{c3},{c4}")
    print("-" * 72)
    results = [
        ("J1 幂等且非可逆", j1_all),
        ("J2 核维数 N-1", j2_all),
        ("J3 一步饱和与交替收敛", j3_all),
        ("J4 复合核不减", j4_all),
        ("J5 恒真检验（对照全 FAIL）", j5),
    ]
    for name, ok in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    n_pass = sum(1 for _, ok in results if ok)
    print(f"判据计数：{n_pass}/5")
    print("=" * 72)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    if hist_plot is not None:
        axes[0].semilogy(hist_plot)
        axes[0].set_title("alternating projection convergence (N=32)")
        axes[0].set_xlabel("iteration")
        axes[0].set_ylabel("norm")
    axes[1].plot([r[0] for r in rows], [r[1] for r in rows], "o-")
    axes[1].plot([r[0] for r in rows], [r[0] - 1 for r in rows], "--")
    axes[1].set_title("kernel dimension vs N")
    axes[1].set_xlabel("N")
    axes[1].set_ylabel("dim ker P")
    fig.tight_layout()
    fig.savefig("images/p1663_projection_arrow.png", dpi=140)
    print("图已保存：images/p1663_projection_arrow.png")


if __name__ == "__main__":
    main()
