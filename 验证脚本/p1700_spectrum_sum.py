# -*- coding: utf-8 -*-
"""p1700_spectrum_sum.py -- 份额往返的多模式谱求和（第 1700 号）。

模型：真空 |0> 与 N 个双粒子模式 |k>，只经对产生耦合：
    H = sum_k Delta_k |k><k| + sum_k g_k (|0><k| + |k><0|)

判据 S1 至 S5：
    S1 自能谱表示（Dyson 求和精确）
    S2 一阶修正等于谱求和（按 M^-2 收敛）
    S3 单模退化与四阶项（复现第 1687 号 W4）
    S4 连续极限（谱积分，按 N^-2 收敛）
    S5 自能方程的根即全谱
对照一 零耦合；对照二 谱压成单模（差 56%）；对照三 恒真自检。

运行：python 验证脚本/p1700_spectrum_sum.py
确定性，无随机数（谱与 z 均为固定表）。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = "images/p1700_spectrum_sum.png"


def hamiltonian(deltas, gs):
    """真空 + N 个双粒子模式的 (N+1)x(N+1) 实对称矩阵。"""
    deltas = np.asarray(deltas, dtype=float)
    gs = np.asarray(gs, dtype=float)
    N = len(deltas)
    H = np.zeros((N + 1, N + 1))
    for k in range(N):
        H[k + 1, k + 1] = deltas[k]
        H[0, k + 1] = H[k + 1, 0] = gs[k]
    return H


def self_energy(z, deltas, gs):
    """Sigma(z) = sum_k g_k^2 / (z - Delta_k)。"""
    return np.sum(np.asarray(gs) ** 2 / (z - np.asarray(deltas)))


def g00_dyson(z, deltas, gs):
    return 1.0 / (z - self_energy(z, deltas, gs))


def g00_exact(z, H):
    """[(z-H)^-1]_{00}，解一次线性方程取第 0 分量。"""
    n = H.shape[0]
    rhs = np.zeros(n, dtype=complex)
    rhs[0] = 1.0
    return np.linalg.solve(z * np.eye(n) - H, rhs)[0]


def relerr(a, b):
    return abs(a - b) / abs(b)


# ---------------------------------------------------------------- S1
def crit_S1():
    """自能谱表示：三组谱 x 六个复 z。"""
    specs = {
        1: (np.array([2.3]), np.array([0.4])),
        3: (np.array([1.1, 2.4, 4.0]), np.array([0.35, 0.22, 0.12])),
        8: (np.array([0.8, 1.3, 2.0, 2.9, 3.6, 4.4, 5.2, 6.1]),
            np.array([0.30, 0.26, 0.20, 0.17, 0.13, 0.10, 0.08, 0.06])),
    }
    zs = [0.5 + 1.2j, 2.0 + 0.8j, 3.3 + 2.5j, 6.5 + 1.0j, 9.0 + 3.5j, 12.0 + 0.4j]
    worst = 0.0
    rows = []
    for N, (deltas, gs) in specs.items():
        H = hamiltonian(deltas, gs)
        for z in zs:
            ex = g00_exact(z, H)
            dy = g00_dyson(z, deltas, gs)
            e = relerr(ex, dy)
            worst = max(worst, e)
            rows.append((N, z, e))
    print("S1 自能谱表示（Dyson 求和）")
    for N, z, e in rows:
        print("   N=%d  z=%.1f%+.1fj  相对偏差 %.3e" % (N, z.real, z.imag, e))
    ok = worst < 1e-10
    print("  最大相对偏差 %.3e  -> %s" % (worst, "通过" if ok else "判否"))
    return ok, worst


# ---------------------------------------------------------------- S2
def crit_S2():
    """一阶修正等于谱求和，扫整体能标 M。"""
    Ms = np.array([10.0, 30.0, 100.0, 300.0, 1000.0])
    shape = np.array([1.0, 2.0, 3.0])
    gs = np.full(3, 0.5 / np.sqrt(3.0))  # G^2 = 0.25
    errs = []
    print("S2 一阶修正等于谱求和（N=3，G^2=0.25）")
    for M in Ms:
        deltas = M * shape
        H = hamiltonian(deltas, gs)
        E_num = np.linalg.eigvalsh(H)[0]
        E2 = -np.sum(gs ** 2 / deltas)
        e = relerr(E_num, E2)
        errs.append(e)
        print("   M=%7.0f  E_精确=%.12e  E^(2)=%.12e  相对偏差 %.3e"
              % (M, E_num, E2, e))
    errs = np.array(errs)
    slope = np.polyfit(np.log(Ms), np.log(errs), 1)[0]
    ratios = errs[1:] / errs[:-1]
    print("  拟合斜率 %.4f（期望 -2）；相邻档比值 %s" %
          (slope, np.array2string(ratios, precision=4)))
    ok = (-2.3 <= slope <= -1.7)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, errs, Ms, slope


# ---------------------------------------------------------------- S3
def crit_S3():
    """单模退化：二阶与四阶。复现第 1687 号 W4 的 0.25%。"""
    delta, g = 10.0, 0.5
    H = hamiltonian([delta], [g])
    E_num = np.linalg.eigvalsh(H)[0]
    E2 = -g ** 2 / delta
    E4 = (g ** 2 / delta) * (g ** 2 / delta ** 2)
    dev2 = relerr(E_num, E2)
    dev4 = relerr(E_num, E2 + E4)
    print("S3 单模退化（Delta=10, g=0.5）")
    print("   E_精确 = %.15e" % E_num)
    print("   纯二阶 偏差 %.4f%%（第 1687 号 W4 同档读 0.25%%）" % (100 * dev2))
    print("   加四阶 偏差 %.3e" % dev4)
    ok = (dev2 < 3e-3) and (dev4 < 1e-4)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, dev2, dev4


# ---------------------------------------------------------------- S4
def crit_S4():
    """连续极限：rho ~ omega^2 的等质量分位采样，求和对谱积分。

    中点法则对凸函数低估积分，故 R_N < 1；收敛阶用相邻档比值判，
    末两档比值应趋 4（阶数 2），斜率只在渐近段（N>=64）拟合。
    """
    wa, wb = 1.0, 4.0
    Ns = np.array([32, 64, 128, 256, 512])
    g2 = 1e-2  # G^2 = g2，每一项 g_k^2 = g2/N
    I = -g2 * 1.5 * (wb ** 2 - wa ** 2) / (wb ** 3 - wa ** 3)
    Rs = []
    print("S4 连续极限（rho∝ω²，[1,4]，G^2=1e-2）")
    for N in Ns:
        u = (np.arange(N) + 0.5) / N
        wk = (wa ** 3 + u * (wb ** 3 - wa ** 3)) ** (1.0 / 3.0)
        gs = np.sqrt(g2 / N) * np.ones(N)
        dE2 = -np.sum(gs ** 2 / wk)
        R = dE2 / I
        Rs.append(R)
        print("   N=%4d  谱求和=%.12e  谱积分=%.12e  1-R_N=%+.3e"
              % (N, dE2, I, 1.0 - R))
    devs = 1.0 - np.array(Rs)
    q = devs[:-1] / devs[1:]
    slope = np.polyfit(np.log(Ns[1:]), np.log(devs[1:]), 1)[0]
    print("  相邻档比值 %s（期望 4）" % np.array2string(q, precision=3))
    print("  渐近段拟合斜率 %.4f（期望 -2）；全部 R_N<1：%s"
          % (slope, all(r < 1.0 for r in Rs)))
    ok = (all(r < 1.0 for r in Rs)) and (3.4 <= q[-1] <= 4.6)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, Rs, Ns, slope


# ---------------------------------------------------------------- S5
def crit_S5():
    """自能方程的根即全谱。"""
    deltas = np.array([1.0, 1.8, 2.6, 3.5, 5.0])
    gs = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
    N = len(deltas)
    H = hamiltonian(deltas, gs)
    ev = np.linalg.eigvalsh(H)

    def F_terms(lam):
        p = np.prod(lam - deltas)
        s = 0.0
        for k in range(N):
            q = np.prod([lam - deltas[l] for l in range(N) if l != k])
            s += gs[k] ** 2 * q
        return lam * p - s, p, s

    print("S5 自能方程的根即全谱（N=5）")
    worst = 0.0
    for lam in ev:
        F, p, s = F_terms(lam)
        scale = max(abs(p), abs(s))
        r = abs(F) / scale
        worst = max(worst, r)
        print("   λ=%+.12f  |F|/scale=%.3e" % (lam, r))
    gap = np.diff(ev).min()
    print("  最小本征值间距 %.4f" % gap)
    ok = (worst < 1e-10) and (gap > 1e-3)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, worst, gap, ev


# ---------------------------------------------------------------- 对照
def controls():
    print("对照一 零耦合")
    deltas = np.array([1.1, 2.4, 4.0])
    gs = np.zeros(3)
    H = hamiltonian(deltas, gs)
    ev = np.linalg.eigvalsh(H)
    shift = abs(ev[0]) / 1.0
    dy = g00_dyson(2.0 + 0.7j, deltas, gs)
    ex = g00_exact(2.0 + 0.7j, H)
    print("   基态 = %.3e（应为 0），相对 %.3e" % (ev[0], shift))
    print("   G00 精确 %.12e 对 1/z %.12e，偏差 %.3e"
          % (ex.real, dy.real, relerr(ex, dy)))
    ok1 = shift < 1e-15 and relerr(ex, dy) < 1e-14
    print("   判否成立：%s" % ok1)

    print("对照二 谱压成单模（Δ=(1,4)，g_k=g/√2）")
    d2 = np.array([1.0, 4.0])
    g2s = np.array([1.0, 1.0]) / np.sqrt(2.0)
    sum_form = np.sum(g2s ** 2 / d2)
    G2 = np.sum(g2s ** 2)
    avg_form = G2 / d2.mean()
    ratio = sum_form / avg_form
    print("   谱求和 = %.6f，G^2/平均Δ = %.6f，比值 %.6f（期望 1.5625）"
          % (sum_form, avg_form, ratio))
    ok2 = abs(ratio - 1.5625) < 0.01
    print("   判否成立：%s" % ok2)

    print("对照三 恒真自检（精确值比精确值）")
    H3 = hamiltonian([1.0, 2.0], [0.2, 0.2])
    E3 = np.linalg.eigvalsh(H3)[0]
    print("   自比自偏差 %.3e（应为 0，证明该形态不含信息）" % relerr(E3, E3))
    return ok1, ok2, ratio


# ---------------------------------------------------------------- 图
def make_figure(errs, Ms, slope, Rs, Ns, slope4):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    ax.loglog(Ms, errs, "o-", color="#2b6cb0", label="数值对二阶谱求和")
    ref = errs[0] * (Ms / Ms[0]) ** (-2.0)
    ax.loglog(Ms, ref, "--", color="#a0aec0", label="斜率 -2 参考")
    ax.set_xlabel("整体能标 M")
    ax.set_ylabel("相对偏差")
    ax.set_title("S2 一阶修正的谱求和（拟合斜率 %.2f）" % slope)
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.25)

    ax = axes[1]
    devs = 1.0 - np.array(Rs)
    ax.loglog(Ns, devs, "s-", color="#c53030", label="1 - R_N")
    ref = devs[0] * (Ns / Ns[0]) ** (-2.0)
    ax.loglog(Ns, ref, "--", color="#a0aec0", label="斜率 -2 参考")
    ax.set_xlabel("模式数 N")
    ax.set_ylabel("对谱积分的相对偏差")
    ax.set_title("S4 连续极限（拟合斜率 %.2f）" % slope4)
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(IMG, dpi=150)
    print("图已存 %s" % IMG)


def main():
    print("=" * 68)
    print("第 1700 号 份额往返的多模式谱求和")
    print("=" * 68)
    ok1, w1 = crit_S1()
    ok2, errs, Ms, slope = crit_S2()
    ok3, dev2, dev4 = crit_S3()
    ok4, Rs, Ns, slope4 = crit_S4()
    ok5, w5, gap, ev = crit_S5()
    c1, c2, ratio = controls()
    make_figure(errs, Ms, slope, Rs, Ns, slope4)

    total = sum([ok1, ok2, ok3, ok4, ok5])
    print("=" * 68)
    print("判据通过 %d/5" % total)
    print("S1 %s  S2 %s  S3 %s  S4 %s  S5 %s"
          % tuple("通过" if x else "判否" for x in (ok1, ok2, ok3, ok4, ok5)))
    print("对照一 %s  对照二 %s（比值 %.4f）" %
          ("成立" if c1 else "失败", "成立" if c2 else "失败", ratio))
    print("=" * 68)


if __name__ == "__main__":
    main()
