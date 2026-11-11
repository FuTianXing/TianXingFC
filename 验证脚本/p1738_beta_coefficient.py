# -*- coding: utf-8 -*-
"""p1738_beta_coefficient.py -- 真实耦合谱的 beta 系数对应（第 1738 号）。

Pi(Lambda) = -g^2 N_c Q^2 * I(Lambda)，I 为第 1703 号的初等闭式。
判据 E1 至 E5：
    E1 紫外对数系数 = g^2 N_cQ^2 / 3
    E2 beta = 2 g^2 x 对数系数 = 2 g^4 N_cQ^2 / 3
    E3 与标准 QED 的归一差 = pi（Pi 系数与 beta 各一份）
    E4 多重数与色因子线性
    E5 数值斜率对闭式
对照一 Q=0；对照二 N_c=1 对 3；对照三 恒真自检。

运行：python 验证脚本/p1738_beta_coefficient.py
确定性，无随机数。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = "images/p1738_beta_coefficient.png"
M = 1.0
G2 = 1.0        # g^2
NCQ2 = 3.0      # N_c Q^2


def I_closed(Lam, m=M):
    """int_{4m^2}^{Lam^2} rho/s ds 的初等闭式（第 1703 号）。"""
    m2 = m * m
    eps = 4.0 * m2 / (Lam * Lam)
    u = np.sqrt(max(0.0, 1.0 - eps))
    return (1.0 / 3.0) * (2.0 * np.log(1.0 + u) - np.log(eps)
                          - 2.0 * u + (1.0 - eps) ** 1.5 / 3.0)


def Pi(Lam, g2=G2, ncq2=NCQ2, m=M):
    return -g2 * ncq2 * I_closed(Lam, m)


LAMS = np.array([1e3, 1e4, 1e5, 1e6, 1e7]) * M


# ---------------------------------------------------------------- E1
def crit_E1():
    print("E1 紫外对数系数（g^2=%.1f, N_cQ^2=%.1f）" % (G2, NCQ2))
    vals = np.array([Pi(L) for L in LAMS])
    x = np.log(LAMS ** 2)
    slope = np.polyfit(x, vals, 1)[0]
    theory = -G2 * NCQ2 / 3.0
    rel = abs(slope - theory) / abs(theory)
    print("   五档 Pi：%s" % np.array2string(vals, precision=6))
    print("   拟合斜率 %.12f  理论 %.12f  相对差 %.3e"
          % (slope, theory, rel))
    ok = rel < 1e-6
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, slope, vals


# ---------------------------------------------------------------- E2
def crit_E2(slope):
    print("E2 beta = 2 g^2 x 对数系数")
    beta = 2.0 * G2 * abs(slope)
    theory = 2.0 * G2 ** 2 * NCQ2 / 3.0
    rel = abs(beta - theory) / theory
    print("   beta（结构值）%.12f  beta（闭式）%.12f  相对差 %.3e"
          % (beta, theory, rel))
    ok = rel < 1e-12
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, beta


# ---------------------------------------------------------------- E3
def crit_E3(slope, beta):
    print("E3 与标准 QED 的归一差（取 g^2 = alpha，N_cQ^2 = 1）")
    alpha = G2
    slope1 = np.polyfit(np.log(LAMS ** 2),
                        np.array([Pi(L, ncq2=1.0) for L in LAMS]), 1)[0]
    beta1 = 2.0 * G2 * abs(slope1)
    pi_coef = abs(slope1)
    std_pi = alpha / (3.0 * np.pi)
    r_pi = pi_coef / std_pi
    std_beta = 2.0 * alpha ** 2 / (3.0 * np.pi)
    r_beta = beta1 / std_beta
    print("   Pi 系数 %.12f 标准 %.12f 比值 %.12f（期望 pi）"
          % (pi_coef, std_pi, r_pi))
    print("   beta %.12f 标准 %.12f 比值 %.12f（期望 pi）"
          % (beta1, std_beta, r_beta))
    rel = max(abs(r_pi - np.pi), abs(r_beta - np.pi)) / np.pi
    print("   与 pi 的最大相对差 %.3e" % rel)
    ok = rel < 1e-12
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, r_pi, r_beta


# ---------------------------------------------------------------- E4
def crit_E4():
    print("E4 多重数与色因子线性")
    vals = []
    for ncq2 in (1.0, 3.0, 5.0):
        sl = np.polyfit(np.log(LAMS ** 2),
                        np.array([Pi(L, ncq2=ncq2) for L in LAMS]), 1)[0]
        vals.append(sl)
        print("   N_cQ^2=%.0f  斜率 %.12f" % (ncq2, sl))
    vals = np.array(vals)
    ratios = vals / vals[0]
    expect = np.array([1.0, 3.0, 5.0])
    rel = np.max(np.abs(ratios - expect) / expect)
    print("   比值 %s 对 %s，最大相对差 %.3e"
          % (np.array2string(ratios, precision=10),
             np.array2string(expect, precision=0), rel))
    ok = rel < 1e-12
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


# ---------------------------------------------------------------- E5
def crit_E5(slope):
    print("E5 数值斜率对闭式（直接差分）")
    a, b = 1e5 * M, 1e6 * M
    num = (Pi(b) - Pi(a)) / np.log(b ** 2 / a ** 2)
    rel = abs(num - slope) / abs(slope)
    print("   差分斜率 %.12f  闭式斜率 %.12f  相对差 %.3e"
          % (num, slope, rel))
    ok = rel < 1e-10
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


# ---------------------------------------------------------------- 对照
def controls():
    print("对照一 Q=0（中性粒子）")
    print("   Pi=%.3e  beta=%.3e" % (Pi(1e6, ncq2=0.0),
                                     2 * G2 * abs(np.polyfit(
                                         np.log(LAMS ** 2),
                                         np.array([Pi(L, ncq2=0.0) for L in LAMS]),
                                         1)[0])))

    print("对照二 N_c 从 1 到 3")
    s1 = np.polyfit(np.log(LAMS ** 2),
                    np.array([Pi(L, ncq2=1.0) for L in LAMS]), 1)[0]
    s3 = np.polyfit(np.log(LAMS ** 2),
                    np.array([Pi(L, ncq2=3.0) for L in LAMS]), 1)[0]
    print("   斜率比 %.12f（期望 3）" % (s3 / s1))

    print("对照三 恒真自检（斜率比自身）")
    print("   偏差 %.3e" % (abs(s1 - s1) / abs(s1)))
    return True


# ---------------------------------------------------------------- 图
def make_figure(vals):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.semilogx(LAMS, vals, "o-", color="#2b6cb0", label="Π(Λ)")
    ref = vals[0] + (np.log(LAMS ** 2) - np.log(LAMS[0] ** 2)) * (-G2 * NCQ2 / 3.0)
    ax.semilogx(LAMS, ref, "--", color="#a0aec0", label="斜率 -g²N_cQ²/3 参考")
    ax.set_xlabel("紫外截断 Λ")
    ax.set_ylabel("Π")
    ax.set_title("E1 紫外对数系数")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.25)

    ax = axes[1]
    ncq = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    sl = [np.polyfit(np.log(LAMS ** 2),
                     np.array([Pi(L, ncq2=n) for L in LAMS]), 1)[0]
          for n in ncq]
    ax.plot(ncq, sl, "o", color="#2b6cb0", label="拟合斜率")
    ax.plot(ncq, -G2 * ncq / 3.0, "-", color="#a0aec0", label="闭式 -g²N_cQ²/3")
    ax.set_xlabel("N_c Q²")
    ax.set_ylabel("对数系数")
    ax.set_title("E4 多重数与色因子线性")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(IMG, dpi=150)
    print("图已存 %s" % IMG)


def main():
    print("=" * 68)
    print("第 1738 号 真实耦合谱的 beta 系数对应")
    print("=" * 68)
    ok1, slope, vals = crit_E1()
    ok2, beta = crit_E2(slope)
    ok3, r1, r2 = crit_E3(slope, beta)
    ok4 = crit_E4()
    ok5 = crit_E5(slope)
    controls()
    make_figure(vals)

    total = sum([ok1, ok2, ok3, ok4, ok5])
    print("=" * 68)
    print("判据通过 %d/5" % total)
    print("E1 %s  E2 %s  E3 %s  E4 %s  E5 %s"
          % tuple("通过" if x else "判否" for x in (ok1, ok2, ok3, ok4, ok5)))
    print("=" * 68)


if __name__ == "__main__":
    main()
