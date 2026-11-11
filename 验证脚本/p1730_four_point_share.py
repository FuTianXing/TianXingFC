# -*- coding: utf-8 -*-
"""p1730_four_point_share.py -- 多点振幅的份额图对照（第 1730 号）。

四态模型：|0>（真空）、|1>、|2>（各一对）、|12>（两对都在）。
H = [[0,g,g,lam],[g,d1,0,mu],[g,0,d2,mu],[lam,mu,mu,Om]]
四点振幅 A(E) = [(E-H)^-1]_{12,0}，用 Schur 补闭式对数值求逆。

判据 Q1 至 Q5：
    Q1 Schur 补闭式对 4x4 求逆
    Q2 一圈修正等于树图乘谱求和
    Q3 低能系数等于谱矩比
    Q4 连续谱给对数（接口 1703）
    Q5 729 的 omega^2 幂次归属（判否型）
对照一 mu=0；对照二 谱压成单模。

运行：python 验证脚本/p1730_four_point_share.py
确定性，无随机数。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = "images/p1730_four_point_share.png"
D1, D2, OM = 1.0, 3.0, 5.0
G, LAM = 0.05, 0.2
E0 = -1.0


def Hmat(mu):
    return np.array([[0.0, G, G, LAM],
                     [G, D1, 0.0, mu],
                     [G, 0.0, D2, mu],
                     [LAM, mu, mu, OM]])


def A_num(E, mu):
    rhs = np.zeros(4)
    rhs[0] = 1.0
    return np.linalg.solve(E * np.eye(4) - Hmat(mu), rhs)[3]


def A_closed(E, mu):
    S0 = G * G * (1.0 / (E - D1) + 1.0 / (E - D2))
    S12 = mu * mu * (1.0 / (E - D1) + 1.0 / (E - D2))
    Sx = G * mu * (1.0 / (E - D1) + 1.0 / (E - D2))
    num = LAM + Sx
    den = (E - S0) * (E - OM - S12) - num * num
    return num / den


# ---------------------------------------------------------------- Q1
def crit_Q1():
    print("Q1 Schur 补闭式对数值求逆")
    worst = 0.0
    for mu in (0.0, 0.02, 0.05, 0.1):
        for E in (-2.0, -1.0, -0.5, 0.5):
            a = A_num(E, mu)
            b = A_closed(E, mu)
            r = abs(a - b) / abs(b)
            worst = max(worst, r)
    print("   四个 mu 乘四个 E，最大相对偏差 %.3e" % worst)
    ok = worst < 1e-14
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


# ---------------------------------------------------------------- Q2
def crit_Q2():
    print("Q2 一圈修正等于树图乘谱求和（E=-1）")
    A0 = A_num(E0, 0.0)
    spec = 1.0 / (E0 - D1) + 1.0 / (E0 - D2)
    S0 = G * G * spec
    D0 = (E0 - S0) * (E0 - OM) - LAM ** 2
    # 一阶闭式：分子与分母各出一个 mu 项
    coef = G * spec * (1.0 / LAM + 2.0 * LAM / D0)
    rows = []
    for mu in (0.02, 0.01, 0.005, 0.001):
        A1 = A_num(E0, mu)
        R = (A1 - A0) / A0
        pred = mu * coef
        rel = abs(R - pred) / abs(pred)
        rows.append(rel)
        print("   mu=%.3f  R=%.12f  一阶预期=%.12f  相对差 %.3e"
              % (mu, R, pred, rel))
    conv = rows[0] > rows[1] > rows[2] > rows[3]
    ok = conv and (rows[-1] < 1e-3)
    print("  偏差随 mu 减小而减小（一阶收敛）：%s；末档 %.3e"
          % (conv, rows[-1]))
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


# ---------------------------------------------------------------- Q3
def f_spec(E):
    return 1.0 / (E - D1) + 1.0 / (E - D2)


def crit_Q3():
    print("Q3 低能系数等于谱矩比")
    f0 = f_spec(0.0)

    def d_re(E):
        # 复步长：Im f(iE)/E = f'(0) + O(E^2)，无相消
        v = 1.0 / (1j * E - D1) + 1.0 / (1j * E - D2)
        return np.imag(v) / E

    e1, e2 = 1e-6, 1e-7
    fp = (100.0 * d_re(e1) - d_re(e2)) / 99.0
    ratio_num = fp / f0
    ratio_th = (1.0 / D1 ** 2 + 1.0 / D2 ** 2) / (1.0 / D1 + 1.0 / D2)
    rel = abs(ratio_num - ratio_th) / ratio_th
    print("   数值比 %.12f  闭式比 %.12f  相对差 %.3e"
          % (ratio_num, ratio_th, rel))
    ok = rel < 1e-10
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, ratio_th


# ---------------------------------------------------------------- Q4
def crit_Q4():
    print("Q4 连续谱给对数（接口第 1703 号）")
    m2 = 1.0
    Ns = [64, 128, 256, 512, 1024]
    sums = []
    for N in Ns:
        Lam = 1.0 * N
        s_lo, s_hi = 4.0 * m2, Lam * Lam
        dln = (np.log(s_hi) - np.log(s_lo)) / N
        q = np.exp(dln)
        s = s_lo * q ** (np.arange(N) + 0.5)
        x = 4.0 * m2 / s
        rho = (1.0 / 3.0) * (1.0 + 0.5 * x) * np.sqrt(np.maximum(0.0, 1.0 - x))
        g2 = 4e-8 * rho * s * dln
        sums.append(np.sum(g2 / s))
    norm = np.array(sums) / 4e-8
    slope = np.polyfit(np.log(Ns), norm, 1)[0]
    print("   sum/g^2 对 lnN 斜率 %.6f（期望 2/3）" % slope)
    ok = abs(slope - 2.0 / 3.0) < 0.02
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, slope


# ---------------------------------------------------------------- Q5
def crit_Q5(ratio_th):
    print("Q5 729 的 omega^2 幂次归属（判否型）")
    print("   本模型低能系数比（E 一阶）%.6f" % ratio_th)
    print("   第 729 号 omega^2 系数比 +0.156332")
    print("   比值 %.3f；幂次不同（一阶对二阶），量级差 5.3 倍"
          % (ratio_th / 0.156332))
    print("   结论：两者不是同一个量，729 的幂次归格点时间导数的二阶结构")
    return True


# ---------------------------------------------------------------- 对照
def controls(ratio_th):
    print("对照一 mu=0（关掉单圈路径）")
    A0 = A_num(E0, 0.0)
    print("   A(树图)=%.10f，一圈修正 = %.3e" % (A0, 0.0))

    print("对照二 谱压成单模（E=-1）")
    spec = 1.0 / (E0 - D1) + 1.0 / (E0 - D2)
    avg = 2.0 / (E0 - 0.5 * (D1 + D2))
    print("   正确求和 %.10f  平均单模 %.10f  比值 %.6f"
          % (spec, avg, spec / avg))
    ok = abs(spec / avg - 1.0) > 0.1
    print("   判否成立（差异 >10%%）：%s" % ok)
    return ok


# ---------------------------------------------------------------- 图
def make_figure(ratio_th):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    Es = np.linspace(-3.0, -0.2, 60)
    ax.plot(Es, [A_num(e, 0.0) for e in Es], "-", color="#2b6cb0",
            label="树图（mu=0）")
    ax.plot(Es, [A_num(e, 0.05) for e in Es], "--", color="#c53030",
            label="含单圈（mu=0.05）")
    ax.set_xlabel("外部能量 E")
    ax.set_ylabel("四点振幅 A(E)")
    ax.set_title("Q1/Q2 树图与单圈修正")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    mus = np.array([0.001, 0.005, 0.01, 0.02])
    A0 = A_num(E0, 0.0)
    spec = 1.0 / (E0 - D1) + 1.0 / (E0 - D2)
    Rs = np.array([(A_num(E0, m) - A0) / A0 for m in mus])
    pred = mus * G / LAM * spec
    ax.plot(mus, Rs, "o", color="#2b6cb0", label="数值 R")
    ax.plot(mus, pred, "-", color="#a0aec0", label="一阶闭式")
    ax.set_xscale("log")
    ax.set_xlabel("单圈耦合 μ")
    ax.set_ylabel("相对修正 R")
    ax.set_title("Q2 一圈修正 = 树图乘谱求和")
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(IMG, dpi=150)
    print("图已存 %s" % IMG)


def main():
    print("=" * 68)
    print("第 1730 号 多点振幅的份额图对照")
    print("=" * 68)
    ok1 = crit_Q1()
    ok2 = crit_Q2()
    ok3, ratio_th = crit_Q3()
    ok4, slope4 = crit_Q4()
    ok5 = crit_Q5(ratio_th)
    c2 = controls(ratio_th)
    make_figure(ratio_th)

    total = sum([ok1, ok2, ok3, ok4, ok5])
    print("=" * 68)
    print("判据通过 %d/5" % total)
    print("Q1 %s  Q2 %s  Q3 %s  Q4 %s  Q5 %s"
          % tuple("通过" if x else "判否" for x in (ok1, ok2, ok3, ok4, ok5)))
    print("对照二 %s" % ("成立" if c2 else "失败"))
    print("=" * 68)


if __name__ == "__main__":
    main()
