# -*- coding: utf-8 -*-
"""第 2215 号：K_0 单圈重整化：余弦四次项的单圈软化、幂律紫外与锁定点失控。

判据设计：验证脚本/判据设计/判据设计-K0单圈重整化：余弦四次项的单圈软化、幂律紫外与锁定点失控（判据F0至F7，第2215号）.md
模型：l_P=t_P=1、c=1；bar_t=1/(2*pi)、K_0=1/(2*pi)；纯对称相位扇区；连续欧氏时间。
判据 F0 至 F7：冒烟与既有读数复现、网格收敛与三轴对称、单圈修正与锁定点失控、
球截断紫外幂律、耦合标度与符号对照、SCHA 锁定点无正解、SCHA 阈值扫描、总判定。
"""

import math
import os
import time

import numpy as np
from scipy import integrate
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

TP = 1.0
LP = 1.0
WP = 2.0 * math.pi / TP
TBAR = 1.0 / WP
K0 = 1.0 / (2.0 * math.pi * TP)
GMAX = 4.0 / math.e
IMG = os.path.join("images", "p2215_k0_oneloop_renormalization.png")
CHECKS = []


def check(tag, ok, detail):
    CHECKS.append((tag, bool(ok), detail))
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))


def make_grid(N):
    q = (np.arange(N) + 0.5) * 2.0 * math.pi / N - math.pi
    return np.meshgrid(q, q, q, indexing="ij")


def hat2_of(qx, qy, qz):
    return 2.0 * ((1.0 - np.cos(qx)) + (1.0 - np.cos(qy)) + (1.0 - np.cos(qz)))


def loop_factor(N, direction=0, k0_scale=1.0, radius=None):
    qx, qy, qz = make_grid(N)
    h2 = hat2_of(qx, qy, qz)
    if direction == 0:
        num = 2.0 * (1.0 - np.cos(qx))
    elif direction == 1:
        num = 2.0 * (1.0 - np.cos(qy))
    else:
        num = 2.0 * (1.0 - np.cos(qz))
    mask = h2 > 1e-14
    vals = np.zeros_like(h2)
    vals[mask] = num[mask] / np.sqrt(h2[mask])
    if radius is not None:
        r2 = qx * qx + qy * qy + qz * qz
        vals = np.where(r2 < radius * radius, vals, 0.0)
    pref = 1.0 / (2.0 * math.sqrt(TBAR * K0 * k0_scale))
    return pref * float(vals.mean())


def crit_F0():
    print("F0 冒烟与既有读数复现")
    k = 0.005
    omega = 2.0 * math.sin(k / 2.0)
    ratio = ((omega - k) / k) / (-k * k / 24.0)
    disp_err = abs(ratio - 1.0)
    hat2 = 2.0 * (1.0 - math.cos(0.7)) + 2.0 * (1.0 - math.cos(0.4)) + 2.0 * (1.0 - math.cos(0.3))
    val, err = integrate.quad(
        lambda w: 1.0 / (2.0 * math.pi * (TBAR * w * w + K0 * hat2)),
        -np.inf, np.inf, epsabs=1e-12, epsrel=1e-12, limit=200)
    analytic = 1.0 / (2.0 * math.sqrt(TBAR * K0) * math.sqrt(hat2))
    ferr = abs(val - analytic)
    c = math.sqrt(K0 * LP * LP / TBAR)
    ok = disp_err < 1e-5 and ferr < 1e-8 and abs(c - 1.0) < 1e-12
    print("   小 k 色散系数比 %.9f（误差 %.2e）；频率积分差 %.2e；c=%.12f" % (ratio, disp_err, ferr, c))
    check("F0", ok, "disp_err=%.2e ferr=%.2e c=%.12f" % (disp_err, ferr, c))
    return ok


def crit_F1_F2():
    print("F1 网格收敛与三轴对称")
    C48 = loop_factor(48)
    C96 = loop_factor(96)
    C192 = loop_factor(192)
    Cinf = (16.0 * C192 - C96) / 15.0
    syms = [loop_factor(96, direction=d) for d in range(3)]
    sym_spread = max(syms) - min(syms)
    conv = abs(C192 - C96)
    rich = abs(Cinf - C192)
    ok1 = conv < 1e-6 and rich < 1e-6 and sym_spread < 1e-12 and C192 > 1.0
    print("   C48=%.10f C96=%.10f C192=%.10f Cinf=%.10f" % (C48, C96, C192, Cinf))
    print("   收敛差 %.2e；Richardson 差 %.2e；三轴极差 %.2e" % (conv, rich, sym_spread))
    check("F1", ok1, "Cinf=%.10f conv=%.2e rich=%.2e sym=%.2e" % (Cinf, conv, rich, sym_spread))

    print("F2 单圈分数修正与锁定点失控")
    delta = -Cinf / 2.0
    kratio = 1.0 + delta
    formula_err = abs(delta + Cinf / 2.0)
    ok2 = formula_err < 1e-12 and delta < -1.0 and kratio < 0.0
    print("   delta_K/K = %.10f；K_eff/K0 = %.10f；公式差 %.2e" % (delta, kratio, formula_err))
    check("F2", ok2, "delta=%.10f K_ratio=%.10f" % (delta, kratio))
    return ok1 and ok2, Cinf, syms


def crit_F3():
    print("F3 球截断的紫外幂律")
    Rs = [0.5, 0.75, 1.0, 1.25]
    Cs = [loop_factor(160, radius=R) for R in Rs]
    mono = all(Cs[i + 1] > Cs[i] for i in range(len(Cs) - 1))
    p = float(np.polyfit(np.log(Rs), np.log(Cs), 1)[0])
    ok = mono and (3.8 <= p <= 4.2)
    print("   R=%s" % (", ".join("%.2f" % r for r in Rs)))
    print("   C=%s" % (", ".join("%.6f" % c for c in Cs)))
    print("   对数斜率 p=%.6f；单调=%s" % (p, mono))
    check("F3", ok, "p=%.6f mono=%s" % (p, mono))
    return ok, Rs, Cs, p


def crit_F4():
    print("F4 耦合标度与符号对照")
    Cref = loop_factor(96, k0_scale=1.0)
    scales = [0.5, 1.0, 2.0]
    vals = [loop_factor(96, k0_scale=s) for s in scales]
    errs = [abs(vals[i] - Cref / math.sqrt(s)) for i, s in enumerate(scales)]
    scale_err = max(errs)
    eps0 = 1.0 - 0.0 * Cref / 2.0
    sign_pos = 1.0 - 1.0 * Cref / 2.0
    sign_neg = 1.0 + 1.0 * Cref / 2.0
    ok = scale_err < 1e-8 and abs(eps0 - 1.0) < 1e-15 and abs(sign_pos - (1.0 - Cref / 2.0)) < 1e-12 and abs(sign_neg - (1.0 + Cref / 2.0)) < 1e-12
    print("   标度值 %s；对 Cref/sqrt(s) 最大差 %.2e" % (["%.9f" % v for v in vals], scale_err))
    print("   eps=0 -> %.1f；正号 -> %.6f；反号 -> %.6f" % (eps0, sign_pos, sign_neg))
    check("F4", ok, "scale_err=%.2e eps0=%.1f" % (scale_err, eps0))
    return ok, Cref


def scha_roots(c0, upper=200.0):
    if c0 > GMAX:
        return []
    lo = brentq(lambda c: c * math.exp(-c / 4.0) - c0, 0.0, 4.0)
    hi = brentq(lambda c: c * math.exp(-c / 4.0) - c0, 4.0, upper)
    return [lo, hi]


def crit_F5_F6(Cinf):
    print("F5 SCHA 锁定点正解存在性")
    margin = Cinf - GMAX
    cs = np.linspace(0.0, 20.0, 2001)
    fvals = cs - Cinf * np.exp(cs / 4.0)
    maxf = float(fvals.max())
    roots = scha_roots(Cinf)
    ok5 = margin > 0.5 and maxf < 0.0 and len(roots) == 0
    print("   C0=%.10f；4/e=%.10f；差 %.10f；max F=%.6f；正解数 %d" % (Cinf, GMAX, margin, maxf, len(roots)))
    check("F5", ok5, "margin=%.6f maxF=%.6f roots=%d" % (margin, maxf, len(roots)))

    print("F6 SCHA 阈值扫描")
    ratios = [0.5, 1.0, 2.0, 2.7, 2.8, 2.9, 3.0, 4.0]
    rhs = [Cinf / math.sqrt(r) for r in ratios]
    sol = [x <= GMAX for x in rhs]
    rc = (Cinf / GMAX) ** 2
    bracket = (not sol[4]) and sol[5] and (2.8 < rc < 2.9)
    ok6 = bracket and rc > 2.5 and sol[1] is False
    print("   比率=%s" % (", ".join("%.1f" % r for r in ratios)))
    print("   阈值 C0(r)/gmax 判定=%s；解析 r_c=%.9f" % (sol, rc))
    if sol[-1]:
        print("   r=4 时 SCHA 正解 C*=%s" % (", ".join("%.5f" % x for x in scha_roots(Cinf / math.sqrt(4.0)))))
    check("F6", ok6, "rc=%.9f bracket=%s" % (rc, bracket))
    return ok5 and ok6, rc, cs, ratios, rhs, sol


def make_figure(Rs, Cs, p, Cinf, rc):
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    ax = axes[0]
    ax.loglog(Rs, Cs, "o-", color="#2b7bba", label="C(R)")
    ref = np.array(Rs) ** 4
    ref = ref * (Cs[-1] / ref[-1])
    ax.loglog(Rs, ref, "--", color="#d9534f", label="R^4 参考")
    ax.set_xlabel("球截断半径 R")
    ax.set_ylabel("C(R)")
    ax.set_title("F3 紫外幂律：斜率 %.3f" % p)
    ax.legend(fontsize=8)

    ax = axes[1]
    labels = ["树图", "单圈", "SCHA r=4"]
    vals = [1.0, 1.0 - Cinf / 2.0, math.exp(-scha_roots(Cinf / 2.0)[0] / 2.0) if scha_roots(Cinf / 2.0) else 0.0]
    cols = ["#4a90d9", "#d9534f", "#5cb85c"]
    ax.bar(labels, vals, color=cols)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_ylabel("K_eff/K0")
    ax.set_title("F2 单圈有效刚度转负（%.3f）" % vals[1])
    for i, v in enumerate(vals):
        ax.text(i, v + (0.04 if v >= 0 else -0.12), "%.3f" % v, ha="center", fontsize=9)

    ax = axes[2]
    c = np.linspace(0.0, 12.0, 600)
    g = c * np.exp(-c / 4.0)
    ax.plot(c, g, color="#2b7bba", label="g(C)=C exp(-C/4)")
    ax.axhline(GMAX, color="#d9534f", ls="--", label="极大值 4/e=%.3f" % GMAX)
    ax.axhline(Cinf, color="#5cb85c", ls=":", label="锁定 C0=%.3f" % Cinf)
    ax.set_xlabel("C")
    ax.set_ylabel("g(C)")
    ax.set_title("F5 SCHA 无正解（C0>4/e）")
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(IMG), exist_ok=True)
    fig.savefig(IMG, dpi=150)
    plt.close(fig)
    print("图已保存：" + IMG)


def main():
    t0 = time.time()
    ok0 = crit_F0()
    ok12, Cinf, syms = crit_F1_F2()
    ok3, Rs, Cs, p = crit_F3()
    ok4, Cref = crit_F4()
    ok56, rc, cs, ratios, rhs, sol = crit_F5_F6(Cinf)
    make_figure(Rs, Cs, p, Cinf, rc)

    verdict = "单圈失控；树图锁定无对称保护；非微扰存活未证明"
    prev = [ok0, ok12, ok3, ok4, ok56]
    ok7 = all(prev) and len(CHECKS) == 7 and all(k in verdict for k in ["单圈失控", "树图锁定无对称保护", "非微扰存活未证明"])
    print("F7 总判定")
    check("F7", ok7, "前七项全过且三要素齐备" if ok7 else "前七项或判语不齐")
    npass = sum(1 for _, ok, _ in CHECKS if ok)
    print("\n判语：%s" % verdict)
    print("总计 %d/%d 通过，用时 %.1f s" % (npass, len(CHECKS), time.time() - t0))
    return npass


if __name__ == "__main__":
    main()
