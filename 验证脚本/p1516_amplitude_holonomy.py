# -*- coding: utf-8 -*-
"""第 1516 号判据脚本：偏振的振幅层 holonomy（$H_\\pm$ 的 $4\\pi\\alpha$ 相位）。

A1-A6 判张量层沿闭合回路的相位累积，并与 1474 的矢量层逐档对照。
运行：python 验证脚本/p1516_amplitude_holonomy.py
"""
import os
import sys
import numpy as np

C = 32
HALF = 6
ALPHAS = (0.0, 0.25, 0.5, 1.0)
SEED_OFF = int(os.environ.get("SEED_OFF", "0"))
FAIL = []


def report(tag, detail, ok):
    print("[%s] %-3s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def loop_path(c, h):
    pts = []
    for i in range(c - h, c + h):
        pts.append((i, c - h))
    for j in range(c - h, c + h):
        pts.append((c + h, j))
    for i in range(c + h, c - h, -1):
        pts.append((i, c + h))
    for j in range(c + h, c - h, -1):
        pts.append((c - h, j))
    pts.append((c - h, c - h))
    return pts


def fields():
    y, x = np.mgrid[0:2 * C, 0:2 * C]
    return np.arctan2(y - C, x - C)


def steps(alpha, th, path):
    t = np.array([th[p] for p in path])
    tu = np.unwrap(t)
    psi = alpha * tu
    return np.diff(psi), float(psi[-1] - psi[0])


def vector_holonomy(alpha, th, path):
    dphis, total = steps(alpha, th, path)
    e = np.array([1.0, 0.0, 0.0])
    for d in dphis:
        e = rot_z(d) @ e
    return e, total


def tensor_holonomy(alpha, th, path):
    dphis, total = steps(alpha, th, path)
    h = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0]])
    for d in dphis:
        R = rot_z(d)
        h = R @ h @ R.T
    hp = 0.5 * (h[0, 0] - h[1, 1])
    hx = h[0, 1]
    return hp + 1j * hx, hp - 1j * hx, total


def main():
    th = fields()
    path = loop_path(C, HALF)
    print("[cfg] grid=%dx%d half=%d path=%d pts SEED_OFF=%d"
          % (2 * C, 2 * C, HALF, len(path), SEED_OFF))

    H0p, H0m, _ = tensor_holonomy(0.0, th, path)
    tab = {}
    for a in ALPHAS:
        Hp, Hm, total = tensor_holonomy(a, th, path)
        e, etot = vector_holonomy(a, th, path)
        rp = Hp / H0p
        rm = Hm / H0m
        tab[a] = (rp, rm, Hp, Hm, total, e)
        print("[read] alpha=%.2f  dp=%.9f  dvec=%.9f  Hp/Hp0=(%.6f%+.6fi)  Hm/Hm0=(%.6f%+.6fi)"
              % (a, total, etot, rp.real, rp.imag, rm.real, rm.imag))

    # A1
    rp, rm = tab[0.0][0], tab[0.0][1]
    report("A1", "alpha=0 时 H 比值 %s、%s" % (rp, rm),
           abs(rp - 1) < 1e-12 and abs(rm - 1) < 1e-12)

    # A2
    rp = tab[0.25][0]
    report("A2", "alpha=1/4 的 H+/H+0 = %s（对 -1 偏 %.1e）" % (rp, abs(rp + 1)),
           abs(rp + 1) < 1e-9)

    # A3
    rp, rm = tab[0.5][0], tab[0.5][1]
    report("A3", "alpha=1/2 的 H 比值 %s、%s" % (rp, rm),
           abs(rp - 1) < 1e-9 and abs(rm - 1) < 1e-9)

    # A4
    rp = tab[1.0][0]
    report("A4", "alpha=1 的 H+/H+0 = %s" % rp, abs(rp - 1) < 1e-9)

    # A5：正负螺旋度的相位增量反号
    ok5 = True
    for a in ALPHAS:
        rp, rm = tab[a][0], tab[a][1]
        s = np.angle(rp) + np.angle(rm)
        ok5 = ok5 and abs(s) < 1e-9
    report("A5", "五档 arg(Hp)+arg(Hm) 的最大绝对值（<=1e-9）", ok5)

    # A6：alpha=1/2 的两层符号相反
    e = tab[0.5][5]
    vec_neg = float(np.max(np.abs(e + np.array([1.0, 0.0, 0.0])))) < 1e-9
    ten_pos = abs(tab[0.5][0] - 1) < 1e-9
    report("A6", "alpha=1/2：矢量层 e=-e0 (%s)、张量层 H=+H0 (%s)" % (vec_neg, ten_pos),
           vec_neg and ten_pos)

    # 反向对照：若把 H 当成螺旋度 1（直接乘 e^{2 pi i alpha}），A3 会给 -1
    diag = [np.exp(2j * np.pi * a) for a in ALPHAS]
    print("[diag] 螺旋度1误实现的比值（alpha=1/2 处给 %.3f，与 A3 期望 +1 相反）"
          % diag[2].real)

    print("[verdict] %s" % ("ALL PASS" if not FAIL else "FAIL: " + ",".join(FAIL)))
    if "--plot" in sys.argv:
        plot(tab)


def plot(tab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
    a = np.array(ALPHAS)
    vec = np.abs(np.array([tab[x][4] for x in ALPHAS])) / (2 * np.pi)
    ten = np.array([np.angle(tab[x][2]) for x in ALPHAS]) / (2 * np.pi)

    ax = axes[0]
    ax.plot(a, vec, "o-", ms=5, label=r"vector layer: $\phi=2\pi\alpha$")
    ax.plot(a, ten, "s--", ms=5, mfc="none", label=r"amplitude layer: $\phi=4\pi\alpha$ (mod $2\pi$)")
    ax.plot(a, 2 * a, "k:", lw=0.8, label=r"$2\alpha$")
    ax.set_xlabel(r"winding fraction $\alpha$")
    ax.set_ylabel(r"accumulated phase $/2\pi$")
    ax.set_title("(a) holonomy phase")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(a, [tab[x][0].real for x in ALPHAS], "o-", ms=5, label=r"$\mathrm{Re}(H_+'/H_+)$")
    ax.plot(a, [tab[x][0].imag for x in ALPHAS], "^--", ms=4, mfc="none", label=r"$\mathrm{Im}(H_+'/H_+)$")
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel(r"winding fraction $\alpha$")
    ax.set_ylabel(r"$H_+'/H_+$")
    ax.set_title(r"(b) amplitude-layer response: $1,-1,+1,+1$")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig("images/p1516_amplitude_holonomy.png", dpi=150)
    print("figure saved: images/p1516_amplitude_holonomy.png")


if __name__ == "__main__":
    main()
