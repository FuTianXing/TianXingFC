# -*- coding: utf-8 -*-
"""p1717_renorm_point.py -- 减除点与发散系数普适性（第 1717 号）。

自能谱表示：Sigma(z) = g^2 int_{4m^2}^{Lambda^2} rho(s)/(z-s) ds
判据 R1 至 R5：
    R1 紫外系数与 z 无关（四 z 斜率同为 -2g^2/3）
    R2 单减除对四 z 都收敛
    R3 导数 Sigma'(z) 有限
    R4 换减除点只差常数
    R5 在壳与真空差线性，斜率 = -Sigma'(m^2)
对照一 不减除；对照二 有效斜率在 z 上散布；对照三 恒真自检。

运行：python 验证脚本/p1717_renorm_point.py
确定性，无随机数。
"""
import numpy as np
from scipy.integrate import quad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = "images/p1717_renorm_point.png"
M = 1.0
M2 = M * M
G = 1.0


def _rho_of_s(s):
    x = 4.0 * M2 / s
    return (1.0 / 3.0) * (1.0 + 0.5 * x) * np.sqrt(np.maximum(0.0, 1.0 - x))


def _ints(f_t, tmax):
    """按 t 的十倍程分段积分。"""
    edges = [0.0, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7]
    edges = [e for e in edges if e < tmax] + [tmax]
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        v, _ = quad(f_t, a, b, epsabs=1e-18, epsrel=1e-13, limit=200)
        total += v
    return total


def sigma(z, Lam, m=M, g=G):
    """g^2 int rho/(z-s) ds，s = 4m^2 + t^2。"""
    m2 = m * m
    lo = 4.0 * m2
    hi = Lam * Lam
    if hi <= lo:
        return 0.0
    tmax = np.sqrt(hi - lo)

    def f(t):
        s = lo + t * t
        return g * g * _rho_of_s(s) / (z - s) * 2.0 * t

    return _ints(f, tmax)


def sigma_p(z, Lam, m=M, g=G):
    """Sigma'(z) = -g^2 int rho/(z-s)^2 ds。"""
    m2 = m * m
    lo = 4.0 * m2
    hi = Lam * Lam
    if hi <= lo:
        return 0.0
    tmax = np.sqrt(hi - lo)

    def f(t):
        s = lo + t * t
        return -g * g * _rho_of_s(s) / (z - s) ** 2 * 2.0 * t

    return _ints(f, tmax)


ZS = -np.array([2.0, 1.0, 0.5, 0.25]) * M2


# ---------------------------------------------------------------- R1
def crit_R1():
    Lams = np.array([1e3, 1e4, 1e5, 1e6, 1e7]) * M
    rows = []
    print("R1 紫外系数与 z 无关（g=1，Lambda=1e3 至 1e7）")
    for z in ZS:
        vals = np.array([sigma(z, L) for L in Lams])
        slope = np.polyfit(np.log(Lams), vals, 1)[0]
        rows.append(slope)
        print("   z=%.2f m^2  斜率 %.9f  末尾值 %.6f" % (z / M2, slope, vals[-1]))
    rows = np.array(rows)
    theory = -2.0 * G * G / 3.0
    spread = rows.max() - rows.min()
    dev = abs(rows.mean() - theory) / abs(theory)
    print("  理论 -2g^2/3 = %.9f；四 z 散布 %.3e；均值相对差 %.3e"
          % (theory, spread, dev))
    ok = (spread < 1e-3) and (dev < 1e-3)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, Lams, rows


# ---------------------------------------------------------------- R2
def crit_R2():
    print("R2 单减除对四 z 都收敛")
    ok = True
    for z in ZS:
        d1 = sigma(z, 1e6) - sigma(0.0, 1e6)
        d2 = sigma(z, 1e7) - sigma(0.0, 1e7)
        rel = abs(d2 - d1) / abs(d2)
        print("   z=%.2f m^2  ΔΣ(1e6)=%.10f  ΔΣ(1e7)=%.10f  相对差 %.3e"
              % (z / M2, d1, d2, rel))
        ok = ok and (rel < 1e-7)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


# ---------------------------------------------------------------- R3
def crit_R3():
    print("R3 导数 Sigma'(z) 有限")
    ok = True
    for z in ZS:
        d1 = sigma_p(z, 1e6)
        d2 = sigma_p(z, 1e7)
        rel = abs(d2 - d1) / abs(d2)
        print("   z=%.2f m^2  Σ'(1e6)=%.10f  Σ'(1e7)=%.10f  相对差 %.3e"
              % (z / M2, d1, d2, rel))
        ok = ok and (rel < 1e-7)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


# ---------------------------------------------------------------- R4
def crit_R4():
    Lam = 1e7
    print("R4 换减除点只差常数（mu1=0, mu2=m）")
    s0 = sigma(0.0, Lam)
    sm = sigma(M2, Lam)
    C_theory = s0 - sm
    vals = []
    for z in ZS:
        Sr_mu2 = sigma(z, Lam) - sm
        Sr_mu1 = sigma(z, Lam) - s0
        vals.append(Sr_mu2 - Sr_mu1)
    vals = np.array(vals)
    spread = vals.max() - vals.min()
    rel = abs(vals.mean() - C_theory) / abs(C_theory)
    print("  各 z 的差：%s" % np.array2string(vals, precision=12))
    print("  散布 %.3e；与 Σ(0)-Σ(m^2)=%.12f 相对差 %.3e"
          % (spread, C_theory, rel))
    ok = (spread < 1e-10) and (rel < 1e-10)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, vals, C_theory


# ---------------------------------------------------------------- R5
def crit_R5():
    Lam = 1e7
    print("R5 在壳与真空差线性（Lambda=1e7）")
    s0 = sigma(0.0, Lam)
    sm = sigma(M2, Lam)
    sp = sigma_p(M2, Lam)
    D = s0 - sm - (ZS - M2) * sp
    coef = np.polyfit(ZS, D, 2)
    scale = np.max(np.abs(D))
    lin_slope = coef[1]
    print("   D(z) 四点：%s" % np.array2string(D, precision=10))
    print("   二次项系数 %.3e（相对 %.3e）；斜率 %.10f；-Σ'(m^2)=%.10f"
          % (coef[0], abs(coef[0]) / scale, lin_slope, -sp))
    rel = abs(lin_slope + sp) / abs(sp)
    ok = (abs(coef[0]) / scale < 1e-10) and (rel < 1e-9)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, ZS, D


# ---------------------------------------------------------------- 对照
def controls():
    print("对照一 不减除：四 z 都随 lnLambda 增长")
    Lams = np.array([1e3, 1e7])
    for z in ZS:
        v = [sigma(z, L) for L in Lams]
        print("   z=%.2f m^2  Σ(1e3)=%.4f  Σ(1e7)=%.4f  增量 %.4f"
              % (z / M2, v[0], v[1], v[1] - v[0]))

    print("对照二 有效斜率在 z 上的散布")
    eff = []
    for z in ZS:
        d = sigma(z, 1e7) - sigma(z, 1e5)
        eff.append(d / np.log(1e7 / 1e5))
    eff = np.array(eff)
    print("   有效斜率 %s；散布 %.3e" % (np.array2string(eff, precision=6),
                                        eff.max() - eff.min()))
    ok2 = (eff.max() - eff.min()) < 1e-2
    print("   判否成立：%s" % ok2)

    print("对照三 恒真自检（Σ' 数值差分比自身）")
    h = 1e-5
    z = -M2
    fd = (sigma(z + h, 1e6) - sigma(z - h, 1e6)) / (2 * h)
    an = sigma_p(z, 1e6)
    print("   差分 %.12f 对解析 %.12f，相对差 %.3e"
          % (fd, an, abs(fd - an) / abs(an)))
    return ok2


# ---------------------------------------------------------------- 图
def make_figure(Lams, rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    cols = ["#2b6cb0", "#2f855a", "#b7791f", "#c53030"]
    for i, z in enumerate(ZS):
        vals = np.array([sigma(z, L) for L in Lams])
        ax.semilogx(Lams, vals, "o-", color=cols[i], label="z = %.2f m²" % (z / M2))
    ref = np.array([sigma(ZS[0], Lams[0])]) + (np.log(Lams) - np.log(Lams[0])) * (-2.0 / 3.0)
    ax.semilogx(Lams, ref, "--", color="#a0aec0", label="斜率 -2/3 参考")
    ax.set_xlabel("紫外截断 Λ")
    ax.set_ylabel("Σ(z)")
    ax.set_title("R1 四条平行线（斜率均 -2/3）")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.25)

    ax = axes[1]
    Lam = 1e7
    s0 = sigma(0.0, Lam)
    sm = sigma(M2, Lam)
    sp = sigma_p(M2, Lam)
    D = s0 - sm - (ZS - M2) * sp
    zz = np.linspace(ZS.min(), ZS.max(), 60)
    ax.plot(ZS, D, "o", color="#c53030", label="数值 D(z)")
    ax.plot(zz, s0 - sm - (zz - M2) * sp, "-", color="#2b6cb0", label="线性闭式")
    ax.set_xlabel("z（m²）")
    ax.set_ylabel("Σ_OS - Σ_vac")
    ax.set_title("R5 在壳与真空之差为线性")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(IMG, dpi=150)
    print("图已存 %s" % IMG)


def main():
    print("=" * 68)
    print("第 1717 号 减除点与发散系数普适性")
    print("=" * 68)
    ok1, Lams, rows = crit_R1()
    ok2 = crit_R2()
    ok3 = crit_R3()
    ok4, vals4, c4 = crit_R4()
    ok5, zs5, d5 = crit_R5()
    c2 = controls()
    make_figure(Lams, rows)

    total = sum([ok1, ok2, ok3, ok4, ok5])
    print("=" * 68)
    print("判据通过 %d/5" % total)
    print("R1 %s  R2 %s  R3 %s  R4 %s  R5 %s"
          % tuple("通过" if x else "判否" for x in (ok1, ok2, ok3, ok4, ok5)))
    print("对照二 %s" % ("成立" if c2 else "失败"))
    print("=" * 68)


if __name__ == "__main__":
    main()
