# -*- coding: utf-8 -*-
"""p1703_threshold_spectrum.py -- 阈值谱与紫外截断（第 1703 号）。

谱密度取标准单圈真空极化的标量部分（单位归一）：
    rho(s) = (1/3)(1 + 2m^2/s) sqrt(1 - 4m^2/s),  s >= 4m^2
一阶修正的连续极限：dE2 = -g^2 int rho(s)/s ds。

判据 U1 至 U6：
    U1 谱密度形态（阈值零点、平方根标度、紫外极限 1/3）
    U2 紫外对数：I(Lambda) 对 ln Lambda 斜率 2/3
    U3 标度：只依赖 Lambda/m
    U4 红外对数：I 对 ln(1/m) 斜率 2/3
    U5 离散采样与精确对角化同步、同斜率
    U6 单减除：Sigma(z)-Sigma(0) 对截断收敛
对照一 常数密度且下限固定（红外斜率 0）；对照二 Lambda<2m；对照三 恒真自检。

运行：python 验证脚本/p1703_threshold_spectrum.py
确定性，无随机数。
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = "images/p1703_threshold_spectrum.png"


def rho(s, m2):
    """谱密度；s<=4m^2 处为零。"""
    x = 4.0 * m2 / np.maximum(s, 1e-300)
    return (1.0 / 3.0) * (1.0 + 0.5 * x) * np.sqrt(np.maximum(0.0, 1.0 - x))


def I_numeric(Lam, m):
    """数值积分 int_{4m^2}^{Lambda^2} rho/s ds，用 s=4m^2+t^2 消去端点奇点。"""
    m2 = m * m
    lo = 4.0 * m2
    hi = Lam * Lam
    if hi <= lo:
        return 0.0
    tmax = np.sqrt(hi - lo)

    def g(t):
        s = lo + t * t
        x = lo / s
        return (1.0 / 3.0) * (1.0 + 0.5 * x) * np.sqrt(1.0 - x) / s * 2.0 * t

    val, _ = quad(g, 0.0, tmax, epsabs=1e-15, epsrel=1e-13, limit=400)
    return val


def I_analytic(Lam, m):
    """int rho/s 的初等闭式。"""
    m2 = m * m
    eps = 4.0 * m2 / (Lam * Lam)
    u = np.sqrt(max(0.0, 1.0 - eps))
    return (1.0 / 3.0) * (2.0 * np.log(1.0 + u) - np.log(eps) - 2.0 * u
                          + (1.0 - eps) ** 1.5 / 3.0)


def cum_mass(Lam, m):
    """int_{4m^2}^{Lambda^2} rho ds = Lambda^2/3 * (1-4m^2/Lambda^2)^{3/2}。"""
    m2 = m * m
    return (Lam * Lam / 3.0) * (1.0 - 4.0 * m2 / (Lam * Lam)) ** 1.5


# ---------------------------------------------------------------- U1
def crit_U1():
    m = 1.0
    m2 = m * m
    r0 = rho(4.0 * m2, m2)
    r_inf = rho(1e8 * m2, m2)
    print("U1 谱密度形态（m=1）")
    print("   rho(4m^2) = %.3e" % r0)
    print("   rho(1e8 m^2) = %.12f，与 1/3 差 %.3e" % (r_inf, abs(r_inf - 1.0 / 3.0)))
    ratios = []
    for e in (2, 3, 4, 5, 6):
        d = 10.0 ** (-e)
        ratios.append(rho(4.0 * m2 * (1.0 + d), m2) / np.sqrt(d))
    print("   平方根标度 rho(4m^2(1+d))/sqrt(d)：%s"
          % np.array2string(np.array(ratios), precision=6))
    ok = (abs(r0) < 1e-15) and (abs(r_inf - 1.0 / 3.0) < 1e-7) \
        and (abs(ratios[-1] - 0.5) < 5e-3)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


# ---------------------------------------------------------------- U2
def crit_U2():
    m = 1.0
    Lams = np.array([1e2, 1e3, 1e4, 1e5, 1e6]) * m
    Iv = np.array([I_numeric(L, m) for L in Lams])
    Ia = np.array([I_analytic(L, m) for L in Lams])
    print("U2 紫外对数（m=1）")
    for L, v, a in zip(Lams, Iv, Ia):
        print("   Lambda=%.0e  I数值=%.12f  I闭式=%.12f  差 %.2e"
              % (L, v, a, abs(v - a)))
    slope = np.polyfit(np.log(Lams), Iv, 1)[0]
    print("  对 lnLambda 拟合斜率 %.6f（期望 2/3 = 0.666667）" % slope)
    ok = (abs(slope - 2.0 / 3.0) < 0.005) and (np.max(np.abs(Iv - Ia)) < 1e-10)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, Lams, Iv, slope


# ---------------------------------------------------------------- U3
def crit_U3():
    groups = [(1e4, 1.0), (1e5, 10.0), (1e6, 100.0)]
    vals = [I_numeric(L, m) for L, m in groups]
    spread = max(vals) - min(vals)
    print("U3 标度只依赖 Lambda/m（比值均为 1e4）")
    for (L, m), v in zip(groups, vals):
        print("   Lambda=%.0e  m=%.0f  I=%.12f" % (L, m, v))
    print("  最大差 %.3e" % spread)
    ok = spread < 1e-4
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, spread


# ---------------------------------------------------------------- U4
def crit_U4():
    Lam = 1e6
    ms = np.array([1.0, 0.1, 0.01, 0.001])
    Iv = np.array([I_numeric(Lam, m) for m in ms])
    print("U4 红外对数（Lambda=1e6 固定）")
    for m, v in zip(ms, Iv):
        print("   m=%.3f  I=%.12f" % (m, v))
    slope = np.polyfit(np.log(1.0 / ms), Iv, 1)[0]
    print("  对 ln(1/m) 拟合斜率 %.6f（期望 2/3）" % slope)
    ok = abs(slope - 2.0 / 3.0) < 0.007
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, slope


# ---------------------------------------------------------------- U5
def geometric_modes(N, m, g):
    """几何网格 + 谱质量加权：g_k^2 = g^2 rho(s_k) s_k dln s。

    这样 sum g_k^2/s_k = g^2 dln s sum rho(s_k) -> g^2 int rho dln s = g^2 int rho/s ds。
    s 从 4m^2 到 Lambda^2，Lambda = mN。
    """
    m2 = m * m
    Lam = m * N
    s_lo = 4.0 * m2
    s_hi = Lam * Lam
    dln = (np.log(s_hi) - np.log(s_lo)) / N
    q = np.exp(dln)
    s = s_lo * q ** (np.arange(N) + 0.5)
    g2 = g * g * rho(s, m2) * s * dln
    return s, np.sqrt(g2)


def crit_U5():
    m = 1.0
    g = 2e-4  # 每单位谱质量的耦合平方
    Ns = [64, 128, 256, 512, 1024]
    sums, exact, devs = [], [], []
    print("U5 离散采样与精确对角化（m=1, g=2e-4, Lambda=mN，几何网格）")
    for N in Ns:
        sks, gs = geometric_modes(N, m, g)
        S = np.sum(gs ** 2 / sks)
        E = np.linalg.eigvalsh(hamiltonian(sks, gs))[0]
        sums.append(S)
        exact.append(-E)
        devs.append(abs(E + S) / S)
        print("   N=%4d  sum=%.10e  精确 -E=%.10e  相对偏差 %.2e"
              % (N, S, -E, devs[-1]))
    norm = np.array(sums) / g ** 2
    slope = np.polyfit(np.log(Ns), norm, 1)[0]
    print("  sum/g^2 对 lnN 斜率 %.6f（期望 2/3）" % slope)
    ok = (max(devs) < 1e-2) and (abs(slope - 2.0 / 3.0) < 0.02)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, Ns, sums, exact, slope


def hamiltonian(deltas, gs):
    N = len(deltas)
    H = np.zeros((N + 1, N + 1))
    for k in range(N):
        H[k + 1, k + 1] = deltas[k]
        H[0, k + 1] = H[k + 1, 0] = gs[k]
    return H


# ---------------------------------------------------------------- U6
def sigma_diff(Lam, m, z):
    """Sigma(z) - Sigma(0) = g^2 z int rho/(s(z-s)) ds，取 g^2=1。

    分段积分：被积函数在 t 上跨六个数量级，单段 quad 会报发散。
    """
    m2 = m * m
    lo = 4.0 * m2
    hi = Lam * Lam
    if hi <= lo:
        return 0.0
    tmax = np.sqrt(hi - lo)

    def g(t):
        s = lo + t * t
        x = lo / s
        r = (1.0 / 3.0) * (1.0 + 0.5 * x) * np.sqrt(1.0 - x)
        return z * r / (s * (z - s)) * 2.0 * t

    edges = [0.0, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 1e2, 1e3, 1e4, 1e5, 1e6]
    edges = [e for e in edges if e < tmax] + [tmax]
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        v, _ = quad(g, a, b, epsabs=1e-16, epsrel=1e-13, limit=200)
        total += v
    return total


def crit_U6():
    m = 1.0
    z = -m * m
    Lams = np.array([1e2, 1e3, 1e4, 1e5, 1e6]) * m
    vals = np.array([sigma_diff(L, m, z) for L in Lams])
    print("U6 单减除：Sigma(z)-Sigma(0) 对截断收敛（z=-m^2）")
    for L, v in zip(Lams, vals):
        print("   Lambda=%.0e  差=%.12f" % (L, v))
    rel = abs(vals[-1] - vals[-2]) / abs(vals[-1])
    print("  末两档相对差 %.3e" % rel)
    ok = rel < 1e-6
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, rel, Lams, vals


# ---------------------------------------------------------------- 对照
def controls():
    print("对照一 常数密度、下限固定（红外斜率应为 0）")
    lo2 = 4.0  # 与 m 无关
    ms = np.array([1.0, 0.1, 0.01, 0.001])
    vals = []
    for m in ms:
        Lam = 1e6
        f = lambda s: (1.0 / 3.0) / s
        v, _ = quad(f, lo2, Lam * Lam, epsabs=1e-15, epsrel=1e-13)
        vals.append(v)
    slope = np.polyfit(np.log(1.0 / ms), np.array(vals), 1)[0]
    print("   对 ln(1/m) 斜率 %.3e（期望 0）" % slope)
    ok1 = abs(slope) < 5e-3
    print("   判否成立：%s" % ok1)

    print("对照二 Lambda<2m")
    v = I_numeric(1.0, 1.0)  # Lambda=1 < 2m=2
    print("   I(1, m=1) = %.3e（应为 0）" % v)
    ok2 = abs(v) < 1e-15
    print("   判否成立：%s" % ok2)

    print("对照三 恒真自检（闭式比闭式）")
    a = I_analytic(1e3, 1.0)
    print("   自比自偏差 %.3e" % (abs(a - a) / a))
    return ok1, ok2


# ---------------------------------------------------------------- 图
def make_figure(Lams, Iv, slope, Ns, sums, exact, slope5, g):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    ax.semilogx(Lams, Iv, "o-", color="#2b6cb0", label="数值积分")
    ref = Iv[0] + (np.log(Lams) - np.log(Lams[0])) * (2.0 / 3.0)
    ax.semilogx(Lams, ref, "--", color="#a0aec0", label="斜率 2/3 参考")
    ax.set_xlabel("紫外截断 Λ")
    ax.set_ylabel("I(Λ)")
    ax.set_title("U2 紫外对数（拟合斜率 %.4f）" % slope)
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.25)

    ax = axes[1]
    sn = np.array(sums) / g ** 2
    en = np.array(exact) / g ** 2
    ax.semilogx(Ns, sn, "o-", color="#2b6cb0", label="谱求和 / g²")
    ax.semilogx(Ns, en, "s", color="#c53030", mfc="none", label="精确 -E / g²")
    ref2 = sn[0] + (np.log(Ns) - np.log(Ns[0])) * (2.0 / 3.0)
    ax.semilogx(Ns, ref2, "--", color="#a0aec0", label="斜率 2/3 参考")
    ax.set_xlabel("模式数 N（Λ=mN）")
    ax.set_ylabel("ΔE / g²")
    ax.set_title("U5 离散采样（拟合斜率 %.4f）" % slope5)
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(IMG, dpi=150)
    print("图已存 %s" % IMG)


def main():
    print("=" * 68)
    print("第 1703 号 阈值谱与紫外截断")
    print("=" * 68)
    ok1 = crit_U1()
    ok2, Lams, Iv, slope = crit_U2()
    ok3, spread = crit_U3()
    ok4, slope4 = crit_U4()
    ok5, Ns, sums, exact, slope5 = crit_U5()
    ok6, rel, Lams6, vals6 = crit_U6()
    c1, c2 = controls()
    make_figure(Lams, Iv, slope, Ns, sums, exact, slope5, 2e-4)

    total = sum([ok1, ok2, ok3, ok4, ok5, ok6])
    print("=" * 68)
    print("判据通过 %d/6" % total)
    print("U1 %s  U2 %s  U3 %s  U4 %s  U5 %s  U6 %s"
          % tuple("通过" if x else "判否"
                  for x in (ok1, ok2, ok3, ok4, ok5, ok6)))
    print("对照一 %s  对照二 %s" % ("成立" if c1 else "失败",
                                    "成立" if c2 else "失败"))
    print("=" * 68)


if __name__ == "__main__":
    main()
