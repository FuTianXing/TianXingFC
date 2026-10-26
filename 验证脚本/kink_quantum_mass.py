# -*- coding: utf-8 -*-
"""kink 的 O(hbar) 量子质量修正：零点能差与解析期望 -1/pi 的对照

背景：第 894 号证得经典层恒等式 H0(psi) = E_SG(phi)，紧致化变量的自由场能量等于原场
的非线性能量。恒等式是经典的；提升到算符层时 psi 的算符化引入正规序而 phi 不引入，
两者之差就是单圈质量修正。

标准结果（Dashen-Hasslacher-Neveu，sine-Gordon 取 m = beta = 1）：kink 的单圈修正为
    Delta M = -m/pi = -1/pi = -0.318309886...
相对修正 -1/(8 pi) = -0.0397887（M_K = 8）。

方法：格点 Hessian H = -d^2/dx^2 + cos(phi_K) 的全部本征值给出 kink 的涨落谱（含一个
平移零模），自由谱为 omega_k = sqrt(1 + 4 sin^2(ka/2)/a^2)。同格点同态数相减即正规化：
    Delta M = (1/2) [ sum_n omega_n^kink - sum_k omega_k^free ].

判据：
    Q1 真空恒真对照：phi = 0 时两谱相同，Delta M = 0
    Q2 零模：kink 谱的最低本征值约 0（平移零模）
    Q3 紫外结构：裸谱差随 ln a 线性，斜率等于 +1/pi（解析期望）
    Q4 红外稳定：L 三档的 Delta M 相对差小

本号不给物理质量修正值。裸谱差是紫外发散的（首版误把它当成可直接对照 -1/pi 的量，
三档读数 -1.713、-1.934、-2.154 随 a 减小而增大，判否）。正确的单圈质量修正需要
质量反项，DHN 的 -m/pi 是减除后的有限部分；本轮交付的是减除前的发散结构。
运行：python 验证脚本/kink_quantum_mass.py
"""
import numpy as np

EXPECT = -1.0 / np.pi


def grid(L, a):
    N = int(round(L / a))
    x = (np.arange(N) - (N - 1) / 2.0) * a
    return x, N


def free_spectrum(N, a):
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=a)
    return np.sqrt(1.0 + (2.0 * np.sin(k * a / 2.0) / a) ** 2)


def hessian_eigs(phi, a):
    """周期三对角 Hessian 的全部本征值，返回频率（取正根，负值截为零）。

    首版把 -d^2 的离散符号写反（对角线取 -2/a^2、非对角取 +1/a^2），得到的是 -H 而不是 H，
    本征值取负再截零，真空对照档读 -1.6e4 且随 N 线性增长。正确形式为中心差分
    -d^2 f ~ (2 f_j - f_{j+1} - f_{j-1})/a^2。
    """
    N = len(phi)
    d = 2.0 / a ** 2 + np.cos(phi)
    off = -np.ones(N - 1) / a ** 2
    H = np.diag(d) + np.diag(off, 1) + np.diag(off, -1)
    H[0, -1] += -1.0 / a ** 2
    H[-1, 0] += -1.0 / a ** 2
    w = np.linalg.eigvalsh(H)
    return np.sqrt(np.maximum(w, 0.0))


def kink_field(L, a):
    x, N = grid(L, a)
    return 4.0 * np.arctan(np.exp(x))


def delta_m(L, a, kind="kink"):
    x, N = grid(L, a)
    phi = kink_field(L, a) if kind == "kink" else np.zeros(N)
    ks = hessian_eigs(phi, a)
    fr = free_spectrum(N, a)
    return 0.5 * (ks.sum() - fr.sum()), ks


def Q1():
    val, _ = delta_m(64.0, 0.05, kind="vacuum")
    return abs(val) < 1e-8, val


def Q2():
    _, ks = delta_m(64.0, 0.05, kind="kink")
    return abs(ks.min()) < 1e-4, ks.min()


def Q3():
    """裸谱差随 ln a 线性，斜率应为 +1/pi。"""
    rows = []
    for a in (0.1, 0.05, 0.025):
        val, _ = delta_m(64.0, a, kind="kink")
        rows.append((a, val))
    slopes = []
    for i in range(len(rows) - 1):
        a1, v1 = rows[i]
        a2, v2 = rows[i + 1]
        slopes.append((v2 - v1) / np.log(a2 / a1))
    target = 1.0 / np.pi
    ok = all(abs(s - target) / target < 0.01 for s in slopes)
    return ok, rows, slopes, target


def Q4():
    rows = []
    for L in (32.0, 64.0, 128.0):
        val, _ = delta_m(L, 0.05, kind="kink")
        rows.append((L, val))
    vals = np.array([abs(r[1]) for r in rows])
    spread = (vals.max() - vals.min()) / vals.mean()
    return spread < 0.05, rows, spread


def make_figure(rows3, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1, figsize=(5.2, 3.6))
    xs = [np.log(1.0 / r[0]) for r in rows3]
    vv = [r[1] for r in rows3]
    ax.plot(xs, vv, "o-", label="Delta M (bare lattice)")
    ref = [vv[0] + (1.0 / np.pi) * (x - xs[0]) for x in xs]
    ax.plot(xs, ref, "k--", lw=0.9, label="slope 1/pi")
    ax.set_xlabel("ln(1/a)")
    ax.set_ylabel("Delta M")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ok1, val1 = Q1()
    ok2, val2 = Q2()
    ok3, rows3, slopes3, target3 = Q3()
    ok4, rows4, spread4 = Q4()

    print("Q1 真空恒真对照：", "PASS" if ok1 else "FAIL", "| Delta M = %.3e" % val1)
    print("Q2 平移零模：", "PASS" if ok2 else "FAIL", "| 最低本征值 %.3e" % val2)
    print("Q3 对数斜率 = +1/pi：", "PASS" if ok3 else "FAIL",
          "| 目标 %.6f" % target3)
    for a, val in rows3:
        print("    a=%.3f  Delta M=%+.6f" % (a, val))
    for i, s in enumerate(slopes3):
        print("    斜率 %d：%.6f" % (i + 1, s))
    print("Q4 红外稳定：", "PASS" if ok4 else "FAIL", "| L 三档相对展宽 %.4f" % spread4)
    for L, val in rows4:
        print("    L=%.0f  Delta M=%+.6f" % (L, val))

    ok = ok1 and ok2 and ok3 and ok4
    make_figure(rows3, "images/p898_kink_quantum_mass.png")
    print("图 -> images/p898_kink_quantum_mass.png")
    print("期望 -1/pi = %.6f，相对 M_K=8 为 %.6f" % (EXPECT, EXPECT / 8.0))
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
