"""第 2062 号：黑洞熵改型入口可行性预检——θ 视界量子化无对象、独立熵标度给 A^{3/2} 不是 A。

背景：第 2056? 轮（黑洞熵体系来源侦查）三环节判否，留两条改型入口：θ 在视界面量子化、
独立于面积展开的熵标度推导。本轮判两条入口的对象与标度可行性。

判据：
J1 全体系态计数标度：三维格点系综的态计数熵 S∝N∝V，而面积 A∝V^{2/3}，
   故 S 对 A 的标度是 3/2 次方不是 1 次方（三档半径拟合）；
J2 面积标度的来源：只把自由度限制在面上一层壳时 N∝A（斜率 1）——面积标度是
   人为限制自由度得到的，不是体系态计数的自然结果；
J3 形状无关：球与立方体给同一 3/2 标度，面积标度不是视界几何特有的；
J4 恒真对照：若把任意等值面当"视界"并只数壳层，同样得到 N∝A——任何面都有面积标度，
   「面积标度」本身零信息，除非有独立的系数来源（1/4 已判无候选）。
"""
import os
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def power_law(x, y):
    lx, ly = np.log(x), np.log(y)
    A = np.vstack([lx, np.ones_like(lx)]).T
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    return float(coef[0]), float(coef[1])


def ball_counts(R):
    """半径 R 球内与壳层（厚 1）格点数（三维格点）。"""
    n = int(np.ceil(R)) + 2
    ax = np.arange(-n, n + 1)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    r2 = X ** 2 + Y ** 2 + Z ** 2
    inner = int(np.sum(r2 <= R ** 2))
    outer = int(np.sum(r2 <= (R - 1.0) ** 2)) if R > 1 else 0
    shell = inner - outer
    return inner, shell


def cube_counts(L):
    """半边长 L 立方体内与壳层（厚 1）格点数。"""
    s = 2 * L + 1
    vol = s ** 3
    inner = (s - 2) ** 3 if s > 2 else 0
    return vol, vol - inner


def main():
    # J1：全体系球内格点数 vs 球面积
    R = np.array([10.0, 15.0, 22.0, 30.0, 40.0])
    Ns, As, Nsh = [], [], []
    for r in R:
        n_in, n_sh = ball_counts(r)
        Ns.append(n_in)
        Nsh.append(n_sh)
        As.append(4.0 * np.pi * r ** 2)
    p_all, _ = power_law(As, Ns)
    p_shell, _ = power_law(As, Nsh)

    # J3：立方体对照
    Ls = np.array([8.0, 12.0, 18.0, 25.0])
    Nc, Ac = [], []
    for L in Ls:
        v, _ = cube_counts(int(L))
        Nc.append(v)
        Ac.append(6.0 * (2 * L + 1) ** 2)
    p_cube, _ = power_law(Ac, Nc)

    # 判据
    j1 = bool(abs(p_all - 1.5) < 0.06)
    j2 = bool(abs(p_shell - 1.0) < 0.06)
    j3 = bool(abs(p_cube - 1.5) < 0.10)
    p_ratio = p_all / p_shell  # 期望 1.5
    j4 = bool(abs(p_ratio - 1.5) < 0.10)

    passed = dict(J1=j1, J2=j2, J3=j3, J4=j4)
    n_pass = sum(1 for v in passed.values() if v)

    results = dict(
        J1=dict(R=[float(x) for x in R], N=[int(x) for x in Ns], A=[float(x) for x in As],
                power=p_all, passed=j1),
        J2=dict(shell=[int(x) for x in Nsh], power=p_shell, passed=j2),
        J3=dict(L=[float(x) for x in Ls], N=[int(x) for x in Nc], A=[float(x) for x in Ac],
                power=p_cube, passed=j3),
        J4=dict(power_ratio=p_ratio, passed=j4),
        passed=passed, n_pass=n_pass, n_total=len(passed),
    )
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2062_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    a = ax[0]
    a.loglog(As, Ns, "o-", color="#c0392b", label=f"球内格点 $N\\propto A^{{{p_all:.2f}}}$")
    a.loglog(As, Nsh, "s-", color="#2c6ead", label=f"壳层格点 $N\\propto A^{{{p_shell:.2f}}}$")
    a.set_xlabel("球面积 $A$")
    a.set_ylabel("格点数 $N$")
    a.set_title("(a) 全体系给 3/2 次方，壳层给 1 次方")
    a.legend(fontsize=8)

    b = ax[1]
    b.loglog(Ac, Nc, "^-", color="#27ae60", label=f"立方 $N\\propto A^{{{p_cube:.2f}}}$")
    b.loglog(As, Ns, "o--", color="#c0392b", label=f"球 $N\\propto A^{{{p_all:.2f}}}$")
    b.set_xlabel("面积 $A$")
    b.set_ylabel("格点数 $N$")
    b.set_title("(b) 形状无关")
    b.legend(fontsize=8)

    c = ax[2]
    c.bar(["球（全）", "球（壳）", "立方（全）"], [p_all, p_shell, p_cube],
          color=["#c0392b", "#2c6ead", "#27ae60"], alpha=0.8)
    c.axhline(1.5, color="k", ls=":", lw=1)
    c.axhline(1.0, color="k", ls=":", lw=1)
    for i, v in enumerate([p_all, p_shell, p_cube]):
        c.text(i, v + 0.04, f"{v:.3f}", ha="center", fontsize=9)
    c.set_ylabel("对 $A$ 的拟合幂次")
    c.set_title("(c) 面积标度需人为限制自由度")
    c.set_ylim(0.7, 1.8)

    fig.tight_layout()
    fig.savefig("images/p2062_blackhole_routes.png", dpi=150)
    print("n_pass", n_pass, "of", len(passed))
    print("J1", p_all, "J2", p_shell, "J3", p_cube, "J4", p_ratio)


if __name__ == "__main__":
    main()
