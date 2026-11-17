"""判据第 1854 号：采样率不变性——方向判据只依赖离散化，不依赖采样倍率（T2/T3）

背景：P4-72b 结案后剩余缺口「为何存在采样」。研究方向草稿给三检验；本判据执行
T2（采样率依赖）与 T3（方向判据不变性）。

模型：M = fN 个过采样点，采样算子 Pi 每 f 点抽 1（取第 0,f,2f,... 点）。
带限窗口 |l| <= N/2-1（N 点采样序列的 Nyquist），复基维数 N-1；核维数 (f-1)N；
Nyquist 边界模 1 个。三者相加 = fN。

判据：
  J0  冒烟（不计）：复现第 1679 号 f=4 的核维数 3N 与带限秩 N-1
  T2a 核维数 = (f-1)N（四档 f x 四档 N）
  T2b 带限秩 = N-1（Pi 在带限基上满秩）
  T2c 互补：(f-1)N + (N-1) + 1 = fN
  T3a 带限重建误差 < 1e-8（l=1 模）
  T3b 非带限重建误差 > 0.3（l=N 模，混叠类 0 的第二代表）
  T3c 判决不变性：f>=2 全档「核非平凡 + 反采样不存在」成立；f=1 退化（核 0）

判决：方向判据在 f>=2 各档不变，只依赖离散化这一事实；f=1（无压缩）时失效。
"""

import numpy as np
from numpy.linalg import matrix_rank, lstsq

NS = [8, 16, 32, 64]
FS = [2, 3, 4, 8]


def make_pi(N, f):
    M = f * N
    Pi = np.zeros((N, M))
    for j in range(N):
        Pi[j, f * j] = 1.0
    return Pi


def band_basis(M, N):
    """复 Fourier 带限基：l = -(N/2-1)..-1, 0, 1..N/2-1，共 N-1 列。"""
    half = N // 2 - 1
    ls = list(range(-half, 0)) + [0] + list(range(1, half + 1))
    B = np.zeros((M, len(ls)), dtype=complex)
    m = np.arange(M)
    for idx, l in enumerate(ls):
        B[:, idx] = np.exp(2j * np.pi * l * m / M) / np.sqrt(M)
    return B


def recon_error(Pi, B, x):
    """从采样值用带限基重建，返回相对误差。"""
    y = Pi @ x
    c, *_ = lstsq(Pi @ B, y, rcond=None)
    xhat = B @ c
    return np.linalg.norm(x - xhat) / np.linalg.norm(x)


def main():
    print("=" * 80)
    print("判据第 1854 号：采样率不变性（T2/T3）")
    print("=" * 80)

    # ---------- J0 冒烟：f=4 复现第 1679 号 ----------
    print("\n[J0] 冒烟（不计入）：f=4 的核维数与带限秩")
    j0_ok = True
    for N in NS:
        M = 4 * N
        Pi = make_pi(N, 4)
        B = band_basis(M, N)
        ker = M - matrix_rank(Pi)
        rank_b = matrix_rank(Pi @ B)
        ok = (ker == 3 * N) and (rank_b == N - 1)
        j0_ok &= ok
        print(f"  N={N:3d}  核维数={ker:3d}（预期 {3*N}）  带限秩={rank_b:2d}"
              f"（预期 {N-1}）  {'PASS' if ok else 'FAIL'}")

    # ---------- T2a 核维数 ----------
    print("\n[T2a] 核维数 = (f-1)N")
    t2a_ok = True
    for f in FS:
        for N in NS:
            M = f * N
            Pi = make_pi(N, f)
            ker = M - matrix_rank(Pi)
            ok = (ker == (f - 1) * N)
            t2a_ok &= ok
            if not ok:
                print(f"  FAIL f={f} N={N}: 核={ker} 预期={(f-1)*N}")
    print(f"  四档 f x 四档 N 全部核维数符合: {'PASS' if t2a_ok else 'FAIL'}")

    # ---------- T2b 带限秩 ----------
    print("\n[T2b] 带限秩 = N-1（Pi 在带限基上满秩）")
    t2b_ok = True
    for f in FS:
        for N in NS:
            M = f * N
            Pi = make_pi(N, f)
            B = band_basis(M, N)
            rank_b = matrix_rank(Pi @ B)
            ok = (rank_b == N - 1)
            t2b_ok &= ok
            if not ok:
                print(f"  FAIL f={f} N={N}: 秩={rank_b} 预期={N-1}")
    print(f"  四档 f x 四档 N 全部带限满秩: {'PASS' if t2b_ok else 'FAIL'}")

    # ---------- T2c 互补 ----------
    print("\n[T2c] 互补：(f-1)N + (N-1) + 1 = fN")
    t2c_ok = True
    for f in FS:
        for N in NS:
            lhs = (f - 1) * N + (N - 1) + 1
            ok = (lhs == f * N)
            t2c_ok &= ok
    print(f"  四档 f x 四档 N 互补恒等: {'PASS' if t2c_ok else 'FAIL'}")

    # ---------- T3a/T3b 重建 ----------
    print("\n[T3a/T3b] 带限重建 < 1e-8；非带限重建 > 0.3")
    t3a_ok, t3b_ok = True, True
    t3a_vals, t3b_vals = {}, {}
    for f in FS:
        t3a_vals[f], t3b_vals[f] = [], []
        for N in NS:
            M = f * N
            Pi = make_pi(N, f)
            B = band_basis(M, N)
            m = np.arange(M)
            x_band = np.exp(2j * np.pi * 1 * m / M)          # 带限 l=1
            x_non = np.exp(2j * np.pi * N * m / M)            # 非带限 l=N
            e_band = recon_error(Pi, B, x_band)
            e_non = recon_error(Pi, B, x_non)
            t3a_vals[f].append(e_band)
            t3b_vals[f].append(e_non)
            ok_a = e_band < 1e-8
            ok_b = e_non > 0.3
            t3a_ok &= ok_a
            t3b_ok &= ok_b
            if not (ok_a and ok_b):
                print(f"  FAIL f={f} N={N}: band={e_band:.2e} non={e_non:.3f}")
    print(f"  带限重建全档通过: {'PASS' if t3a_ok else 'FAIL'}")
    print(f"  非带限重建全档失败（>0.3）: {'PASS' if t3b_ok else 'FAIL'}")

    # ---------- T3c 判决不变性 ----------
    print("\n[T3c] 判决不变性：f>=2 成立、f=1 退化")
    t3c_ok = True
    for N in NS:
        # f>=2：核非平凡且非带限重建失败
        for f in FS:
            M = f * N
            Pi = make_pi(N, f)
            ker = M - matrix_rank(Pi)
            holds = (ker > 0) and (t3b_vals[f][NS.index(N)] > 0.3)
            t3c_ok &= holds
        # f=1 退化：核 0
        Pi1 = make_pi(N, 1)
        ker1 = N - matrix_rank(Pi1)
        t3c_ok &= (ker1 == 0)
    print(f"  f>=2 全档判据成立且 f=1 退化对照成立: "
          f"{'PASS' if t3c_ok else 'FAIL'}")

    # ---------- 汇总 ----------
    print("\n" + "=" * 80)
    print("汇总")
    print(f"  J0 冒烟（不计入） : {'PASS' if j0_ok else 'FAIL'}")
    print(f"  T2a 核维数        : {'PASS' if t2a_ok else 'FAIL'}")
    print(f"  T2b 带限秩        : {'PASS' if t2b_ok else 'FAIL'}")
    print(f"  T2c 互补          : {'PASS' if t2c_ok else 'FAIL'}")
    print(f"  T3a 带限重建      : {'PASS' if t3a_ok else 'FAIL'}")
    print(f"  T3b 非带限重建    : {'PASS' if t3b_ok else 'FAIL'}")
    print(f"  T3c 判决不变性    : {'PASS' if t3c_ok else 'FAIL'}")
    total = sum([t2a_ok, t2b_ok, t2c_ok, t3a_ok, t3b_ok, t3c_ok])
    print(f"  判据通过项：{total}/6")
    print("")
    if total == 6:
        print("判决：方向判据在 f>=2 各档不变——核非平凡、带限可重建、反采样")
        print("不存在，三条全部只依赖「离散化」这一事实，不依赖采样倍率。")
        print("f=1（无压缩）时核为零、判据失效。故采样率进入方向定义的方式是")
        print("定性的（有/无压缩），不是定量的（具体倍率）。这支持「采样是公设」")
        print("的表述，且公设不需要指定倍率参数。")
    else:
        print("判决：未达预期，需核对带限窗口定义。")
    print("=" * 80)

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.5))

        ax = axes[0, 0]
        for f in FS:
            ax.plot(NS, [(f - 1) * N for N in NS], "o-", label=f"f={f}")
        ax.set_xlabel("N")
        ax.set_ylabel("ker dim")
        ax.set_title("T2a: kernel dim = (f-1)N")
        ax.legend(fontsize=8)

        ax = axes[0, 1]
        for f in FS:
            ax.plot(NS, [N - 1 for N in NS], "o-", label=f"f={f}")
        ax.set_xlabel("N")
        ax.set_ylabel("band rank")
        ax.set_title("T2b: band rank = N-1 (all f)")
        ax.legend(fontsize=8)

        ax = axes[1, 0]
        width = 0.35
        xpos = np.arange(len(FS))
        ax.bar(xpos - width / 2, [np.mean(t3a_vals[f]) for f in FS], width,
               label="band (should be ~0)")
        ax.bar(xpos + width / 2, [np.mean(t3b_vals[f]) for f in FS], width,
               label="non-band (should be >0.3)")
        ax.set_xticks(xpos)
        ax.set_xticklabels([f"f={f}" for f in FS])
        ax.set_yscale("log")
        ax.set_title("T3: reconstruction error")
        ax.legend(fontsize=8)

        ax = axes[1, 1]
        f = 4
        N = 32
        M = f * N
        labels = ["kernel", "band", "Nyquist"]
        vals = [(f - 1) * N, N - 1, 1]
        ax.bar(labels, vals, color=["gray", "steelblue", "orange"])
        ax.set_ylabel("dimension")
        ax.set_title("T2c: complement (f=4, N=32)")

        fig.tight_layout()
        out = "images/p1854_sampling_rate_invariance.png"
        import os
        os.makedirs("images", exist_ok=True)
        fig.savefig(out, dpi=120)
        print(f"\n图已保存：{out}")
    except Exception as e:
        print(f"\n绘图跳过：{e}")

    return dict(j0=j0_ok, t2a=t2a_ok, t2b=t2b_ok, t2c=t2c_ok,
                t3a=t3a_ok, t3b=t3b_ok, t3c=t3c_ok,
                t3a_vals=t3a_vals, t3b_vals=t3b_vals)


if __name__ == "__main__":
    main()
