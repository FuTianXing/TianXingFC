# -*- coding: utf-8 -*-
"""第1743号：二圈β系数的结构对应——单对数分层、阶数同步与收敛谱矩

判据 S1 至 S5，见判据设计：
内部草稿/判据设计-二圈β系数的结构对应：单对数分层、阶数同步与收敛谱矩（第1743号）.md
"""
import numpy as np
from scipy.integrate import quad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMGDIR = "images"


def rho(x):
    """谱密度 rho(s)，以 x=s/m^2 为自变量，阈值 x=4，紫外 1/3。"""
    if x <= 4.0:
        return 0.0
    return (1.0 / 3.0) * (1.0 + 2.0 / x) * np.sqrt(1.0 - 4.0 / x)


def I1_closed(Lam, m, g):
    """一阶谱积分 g^2 ∫ rho/s ds 的初等闭式（第1703号）。"""
    eps = 4.0 * m * m / (Lam * Lam)
    u = np.sqrt(max(1.0 - eps, 0.0))
    return g * g / 3.0 * (2.0 * np.log(1.0 + u) - np.log(eps)
                          - 2.0 * u + (1.0 - eps) ** 1.5 / 3.0)


def M2_closed(Lam, m, g):
    """二阶谱矩 g^2 ∫ rho/s^2 ds 的有限端闭式。"""
    eps = 4.0 * m * m / (Lam * Lam)
    u = np.sqrt(max(1.0 - eps, 0.0))
    return g * g / (m * m) * (u ** 3 - u ** 5 / 5.0) / 12.0


def E4_closed(Lam, m, g):
    return I1_closed(Lam, m, g) * M2_closed(Lam, m, g)


def seg_integral(f, X):
    """在 [4, X] 上按十倍程分段做 quad。"""
    pts = [4.0]
    p = 10.0
    while p < X:
        pts.append(p)
        p *= 10.0
    pts.append(X)
    tot = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        v, _ = quad(f, a, b, epsabs=1e-15, epsrel=1e-12, limit=200)
        tot += v
    return tot


def M2_num(Lam, m, g):
    X = (Lam / m) ** 2
    return g * g / (m * m) * seg_integral(lambda x: rho(x) / x ** 2, X)


def A_nest(Lam, m, g):
    """套娃骨架：g^2 ∫ rho(s) Pi1(s)/s ds，Pi1 = (g^2/3) ln(s/m^2)。"""
    X = (Lam / m) ** 2
    return g ** 4 / 3.0 * seg_integral(lambda x: rho(x) * np.log(x) / x, X)


results = []


def add(name, ok, detail):
    results.append((name, ok, detail))
    print("%s %s: %s" % ("PASS" if ok else "FAIL", name, detail))


def local_slope(L1, L2, m, g):
    """E4 对 ln(Λ^2) 的局部斜率（约定与第1738号的 c=g^2/3 一致）。"""
    return (E4_closed(L2, m, g) - E4_closed(L1, m, g)) / (np.log(L2 ** 2) - np.log(L1 ** 2))


def main():
    g0, m0 = 1.0, 1.0

    # ---- S1：收敛谱矩 ----
    Lams = [10.0, 1e2, 1e3, 1e4]
    Mlim = g0 * g0 / (15.0 * m0 * m0)
    resid = [1.0 - M2_closed(L, m0, g0) / Mlim for L in Lams]
    ratios = [resid[i] / resid[i + 1] for i in range(len(resid) - 1)]
    ok = abs(ratios[-1] - 100.0) / 100.0 < 1e-6
    add("S1 收敛谱矩（余量比→100）", ok,
        "四档余量%r 相邻比末档%.6f（期望100）" % ([float("%.3e" % r) for r in resid], ratios[-1]))

    # ---- S1b：数值复核 ----
    d1 = abs(M2_num(1e2, m0, g0) - M2_closed(1e2, m0, g0)) / M2_closed(1e2, m0, g0)
    d2 = abs(M2_num(1e3, m0, g0) - M2_closed(1e3, m0, g0)) / M2_closed(1e3, m0, g0)
    ok = max(d1, d2) < 1e-10
    add("S1b 数值积分复核闭式", ok, "相对差 %.3e / %.3e（容差1e-10）" % (d1, d2))

    # ---- S2：单对数分层 ----
    Ls2 = [1e2, 1e3, 1e4, 1e5, 1e6]
    slopes = [local_slope(Ls2[i], Ls2[i + 1], m0, g0) for i in range(len(Ls2) - 1)]
    target = g0 ** 4 / (45.0 * m0 ** 2)
    rel = abs(slopes[-1] - target) / target
    ok = rel < 1e-5
    add("S2 单对数分层（斜率饱和）", ok,
        "末档斜率 %.12e 对闭式 %.12e 相对差 %.3e（容差1e-5）" % (slopes[-1], target, rel))

    # ---- S3：阶数同步 ----
    gs = [1.0, 2.0, 3.0]
    rat = []
    for gg in gs:
        c2 = local_slope(1e5, 1e6, m0, gg)
        c1 = gg * gg / 3.0
        rat.append(c2 / c1)
    r2 = rat[1] / rat[0]
    r3 = rat[2] / rat[0]
    ok = abs(r2 - 4.0) / 4.0 < 1e-10 and abs(r3 - 9.0) / 9.0 < 1e-10
    add("S3 阶数同步（比值∝g^2）", ok,
        "三档比值%r 比值为 %.12f 与 %.12f（期望4与9）" % ([float("%.9f" % x) for x in rat], r2, r3))

    # ---- S4：质量无关纯数 ----
    ms = [1.0, 0.5, 2.0]
    Js = []
    for mm in ms:
        c2 = local_slope(1e5 * mm, 1e6 * mm, mm, g0)
        Js.append(3.0 * mm * mm * c2 / g0 ** 4)
    spread = max(Js) - min(Js)
    ok = spread < 1e-7
    add("S4 质量无关纯数（J=1/15）", ok,
        "三档 J_测%r 散布 %.3e（容差1e-7）" % ([float("%.9f" % x) for x in Js], spread))

    # ---- S5：套娃判否（双对数） ----
    Ls5 = [1e2, 1e3, 1e4, 1e5, 1e6]
    A = [A_nest(L, m0, g0) for L in Ls5]
    sl = [(A[i + 1] - A[i]) / np.log(100.0) for i in range(len(A) - 1)]
    snd = [sl[i + 1] - sl[i] for i in range(len(sl) - 1)]
    target2 = g0 ** 4 / 9.0 * np.log(100.0)
    rels = [abs(s - target2) / target2 for s in snd]
    ok = max(rels) < 1e-4
    add("S5 套娃判否（二阶差分恒为 2g^4 ln10/9）", ok,
        "四档二阶差分%r 对 %.6f 相对差 %r（容差1e-4）"
        % ([float("%.9f" % x) for x in snd], target2, [float("%.2e" % x) for x in rels]))

    # ---- 对照：E4 的二阶差分趋零（单对数与双对数的区分） ----
    # 只取高档（Λ≥1e5），低档受 1/Λ^2 截断污染；另检验随档位下降
    slE = [local_slope(Ls5[i], Ls5[i + 1], m0, g0) for i in range(len(Ls5) - 1)]
    sndE = [slE[i + 1] - slE[i] for i in range(len(slE) - 1)]
    ok = abs(sndE[-1]) < 1e-6 and abs(sndE[-1]) <= abs(sndE[-2])
    add("S5b 对照：E4 二阶差分趋零", ok,
        "四档二阶差分%r 末档 %.2e<1e-6（容差1e-6）"
        % ([float("%.2e" % x) for x in sndE], sndE[-1]))

    # ---- 图：左 E4 斜率饱和 vs 套娃斜率线性增长；右 M2 余量收敛 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    xs = [np.log10(L) for L in Ls2[:-1]]
    axes[0].plot(xs, [s / target for s in slopes], "o-", label="E4 斜率 / (g^4/45m^2)")
    xs5 = [np.log10(L) for L in Ls5[:-1]]
    axes[0].plot(xs5, [s / target2 for s in sl], "s--", label="套娃斜率 / (g^4 ln10/9)")
    axes[0].axhline(1.0, color="gray", lw=0.8, ls=":")
    axes[0].set_xlabel("log10(Λ/m)")
    axes[0].set_ylabel("局部斜率（归一）")
    axes[0].set_title("单对数饱和 vs 套娃线性增长")
    axes[0].legend(fontsize=8)

    axes[1].loglog([L for L in Lams], resid, "o-")
    xs = np.array([L for L in Lams], dtype=float)
    ref = resid[0] * (10.0 / xs) ** 2
    axes[1].loglog(xs, ref, "k--", lw=0.8, label="参考斜率 -2")
    axes[1].set_xlabel("Λ/m")
    axes[1].set_ylabel("1 - M2/(g^2/15m^2)")
    axes[1].set_title("谱矩余量按 1/Λ^2 收敛")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(IMGDIR + "/p1743_two_loop_beta.png", dpi=160)
    print("图已存 images/p1743_two_loop_beta.png")

    npass = sum(1 for _, ok, _ in results if ok)
    print("判据 %d/%d" % (npass, len(results)))
    return 0 if npass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
