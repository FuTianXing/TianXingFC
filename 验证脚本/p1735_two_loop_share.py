# -*- coding: utf-8 -*-
"""p1735_two_loop_share.py -- 两圈的份额图对照（第 1735 号）。

四阶闭式 E4 = (sum g^2/D) (sum g^2/D^2) 拆成串联双往返。
判据 C1 至 C5：
    C1 二阶加四阶对精确基态能量，按 M^-4 收敛
    C2 四阶 = 二阶 x 谱矩
    C3 两圈不等于一圈平方（二模差 15%）
    C4 模式数标度：全同谱下 E4/|E2|^2 与 N 无关
    C5 图论：无不相连双泡（结构判据）
对照一 g=0；对照二 一圈平方。

运行：python 验证脚本/p1735_two_loop_share.py
确定性，无随机数。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = "images/p1735_two_loop_share.png"


def hamiltonian(deltas, gs):
    N = len(deltas)
    H = np.zeros((N + 1, N + 1))
    for k in range(N):
        H[k + 1, k + 1] = deltas[k]
        H[0, k + 1] = H[k + 1, 0] = gs[k]
    return H


def E2(deltas, gs):
    return -np.sum(gs ** 2 / deltas)


def E4(deltas, gs):
    return np.sum(gs ** 2 / deltas) * np.sum(gs ** 2 / deltas ** 2)


def E_one_loop_sq(deltas, gs):
    """错误的「一圈平方」：把第二因子也写成一次方。"""
    return np.sum(gs ** 2 / deltas) ** 2


# ---------------------------------------------------------------- C1
def crit_C1():
    Ms = np.array([10.0, 30.0, 100.0, 300.0, 1000.0])
    shape = np.array([1.0, 2.0, 3.0])
    gs = np.full(3, 0.5 / np.sqrt(3.0))
    errs = []
    print("C1 二阶加四阶对精确基态能量（g^2=0.25）")
    for M in Ms:
        d = M * shape
        H = hamiltonian(d, gs)
        ex = np.linalg.eigvalsh(H)[0]
        appr = E2(d, gs) + E4(d, gs)
        e = abs(ex - appr) / abs(E2(d, gs))
        errs.append(e)
        print("   M=%5.0f  精确=%.12e  二阶+四阶=%.12e  相对偏差 %.3e"
              % (M, ex, appr, e))
    errs = np.array(errs)
    slope = np.polyfit(np.log(Ms), np.log(errs), 1)[0]
    print("  拟合斜率 %.4f（期望 -4）；相邻档比值 %s"
          % (slope, np.array2string(errs[1:] / errs[:-1], precision=4)))
    ok = -4.3 <= slope <= -3.7
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, Ms, errs, slope


# ---------------------------------------------------------------- C2
def crit_C2():
    d = np.array([1.0, 2.0, 3.0])
    gs = np.array([0.3, 0.25, 0.2])
    lhs = E4(d, gs) / abs(E2(d, gs))
    rhs = np.sum(gs ** 2 / d ** 2)
    rel = abs(lhs - rhs) / abs(rhs)
    print("C2 四阶 = 二阶 x 谱矩")
    print("   左端 E4/|E2| = %.15f" % lhs)
    print("   右端 sum g^2/D^2 = %.15f  相对差 %.3e" % (rhs, rel))
    ok = rel < 1e-10
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


# ---------------------------------------------------------------- C3
def crit_C3():
    print("C3 两圈不等于一圈平方")
    g = 1.0
    cases = [
        ("二模 D=(1,4)", np.array([1.0, 4.0]), np.array([1.0, 1.0]) / np.sqrt(2)),
        ("退化 D=(1,1)", np.array([1.0, 1.0]), np.array([1.0, 1.0]) / np.sqrt(2)),
    ]
    ok = True
    for name, d, gs in cases:
        right = E4(d, gs) * (g ** 4)
        wrong = E_one_loop_sq(d, gs) * (g ** 4)
        diff = abs(right - wrong) / right
        print("   %s  正确 %.8f  一圈平方 %.8f  相对差 %.4f"
              % (name, right, wrong, diff))
        if "二模" in name:
            ok = ok and (diff > 0.1)
        else:
            ok = ok and (diff < 1e-12)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


# ---------------------------------------------------------------- C4
def crit_C4():
    print("C4 模式数标度（全同谱 D=1, g=0.05）")
    g = 0.05
    ratios = []
    for N in range(2, 9):
        d = np.ones(N)
        gs = np.full(N, g)
        e2 = E2(d, gs)
        e4 = E4(d, gs)
        r = e4 / (abs(e2) ** 2)
        ratios.append(r)
        print("   N=%d  E2=%.6e  E4=%.6e  E4/|E2|^2=%.12f"
              % (N, e2, e4, r))
    ratios = np.array(ratios)
    spread = ratios.max() - ratios.min()
    print("   散布 %.3e（期望 0，理论值 1/D = 1）" % spread)
    ok = (spread < 1e-12) and (abs(ratios.mean() - 1.0) < 1e-12)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


# ---------------------------------------------------------------- C5
def crit_C5():
    print("C5 图论：无不相连双泡（结构判据）")
    print("   四阶每一项为 0->k->0->l->0，经真空两次，是串联双往返")
    print("   QED 的双泡（两个不相交圈）在本模型无对应：只有一个真空态")
    print("   数值支撑由 C4 承担：E4 对 N 二次、E2 一次，说明两因子都在求和")
    print("  判定 通过（结构）")
    return True


# ---------------------------------------------------------------- 对照
def controls():
    print("对照一 g=0")
    d = np.array([1.0, 2.0])
    gs = np.zeros(2)
    print("   E2=%.3e  E4=%.3e" % (E2(d, gs), E4(d, gs)))

    print("对照二 一圈平方在多个谱型上的差")
    for d in (np.array([1.0, 4.0]), np.array([1.0, 2.0, 3.0]),
              np.array([1.0, 1.5, 2.0, 4.0])):
        gs = np.full(len(d), 1.0 / np.sqrt(len(d)))
        r = E4(d, gs)
        w = E_one_loop_sq(d, gs)
        print("   D=%s  正确 %.8f  错误 %.8f  相对差 %.4f"
              % (np.array2string(d), r, w, abs(r - w) / r))
    return True


# ---------------------------------------------------------------- 图
def make_figure(Ms, errs, slope):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.loglog(Ms, errs, "o-", color="#2b6cb0", label="二阶加四阶的偏差")
    ref = errs[0] * (Ms / Ms[0]) ** (-4.0)
    ax.loglog(Ms, ref, "--", color="#a0aec0", label="斜率 -4 参考")
    ax.set_xlabel("整体能标 M")
    ax.set_ylabel("相对偏差")
    ax.set_title("C1 六阶残差按 M 的 -4 次幂收敛（拟合 %.2f）" % slope)
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.25)

    ax = axes[1]
    labels = ["二模\nD=(1,4)", "三模\nD=(1,2,3)", "四模\nD=(1,1.5,2,4)"]
    rights, wrongs = [], []
    for d in (np.array([1.0, 4.0]), np.array([1.0, 2.0, 3.0]),
              np.array([1.0, 1.5, 2.0, 4.0])):
        gs = np.full(len(d), 1.0 / np.sqrt(len(d)))
        rights.append(E4(d, gs))
        wrongs.append(E_one_loop_sq(d, gs))
    x = np.arange(len(labels))
    ax.bar(x - 0.18, rights, 0.36, color="#2b6cb0", label="正确（两次往返）")
    ax.bar(x + 0.18, wrongs, 0.36, color="#c53030", label="错误（一圈平方）")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("E4")
    ax.set_title("C3 两圈不等于一圈平方")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(IMG, dpi=150)
    print("图已存 %s" % IMG)


def main():
    print("=" * 68)
    print("第 1735 号 两圈的份额图对照")
    print("=" * 68)
    ok1, Ms, errs, slope = crit_C1()
    ok2 = crit_C2()
    ok3 = crit_C3()
    ok4 = crit_C4()
    ok5 = crit_C5()
    controls()
    make_figure(Ms, errs, slope)

    total = sum([ok1, ok2, ok3, ok4, ok5])
    print("=" * 68)
    print("判据通过 %d/5" % total)
    print("C1 %s  C2 %s  C3 %s  C4 %s  C5 %s"
          % tuple("通过" if x else "判否" for x in (ok1, ok2, ok3, ok4, ok5)))
    print("=" * 68)


if __name__ == "__main__":
    main()
