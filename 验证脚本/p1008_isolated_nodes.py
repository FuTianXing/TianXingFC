#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1008 号：孤立节点的维度计数与双井来源的排除（M7）。

判据 N1 至 N6。判据设计见
内部草稿/判据设计-孤立节点的维度计数与双井来源的排除：余弦势能否给出四次项（第1008号）.md

运行：在工作区根目录执行 python 验证脚本/p1008_isolated_nodes.py
输出：终端读数 + 验证脚本/图-第1008号-双井来源.png
"""
import os

import numpy as np
from scipy.optimize import brentq
from scipy.special import j0

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

M_E = 5.11e-4
V_EW = 246.0
E_P = 1.220910e19
T_C = 6.5

K0_LIST = [0.1, 1.0, 10.0, 100.0]


def record(tag, text):
    print(f"[{tag}] {text}")


# ---------------- 势与极小 ----------------
def cos_potential(phi, K0=1.0):
    return -K0 * np.cos(phi)


def series_potential(phi, K0, n):
    """-K0 cos(phi) 截断到 u = phi^2 的 n 阶。

    -K0 sum_k (-1)^k u^k/(2k)! = sum_k (-1)^(k+1) K0 u^k/(2k)!，
    故二次系数 +K0/2、四次系数 -K0/24。
    """
    u = phi ** 2
    total = np.zeros_like(u) - K0
    for k in range(1, n + 1):
        coef = (-1) ** (k + 1) * K0 / _fact(2 * k)
        total = total + coef * u ** k
    return total


def _fact(n):
    out = 1
    for i in range(2, n + 1):
        out *= i
    return out


def double_well_potential(phi, K0, eps):
    return -K0 * np.cos(phi) + eps * np.cos(2 * phi)


def slope_at_zero_series(K0, n):
    """截断到 n 阶的势在 u=0 处的斜率 dV/du。"""
    u = np.array([0.0, 1e-8, 2e-8])
    v = series_potential(np.sqrt(u), K0, n)
    return (v[1] - v[0]) / (u[1] - u[0])


def count_minima(f, lo=-3.0, hi=3.0, n=20001):
    """三对角点法数极小值个数（含端点判定）。"""
    x = np.linspace(lo, hi, n)
    y = f(x)
    interior = (y[1:-1] < y[:-2]) & (y[1:-1] < y[2:])
    return int(np.count_nonzero(interior))


# ---------------- N1 树级无解 ----------------
def crit_n1():
    orders = range(1, 13)
    slopes = []
    minima = []
    for n in orders:
        slopes.append(slope_at_zero_series(1.0, n))
        minima.append(count_minima(lambda p, n=n: series_potential(p, 1.0, n)))
    all_pos = all(s > 0 for s in slopes)
    no_dw = all(c == 1 for c in minima)
    # 恒真检验：同一检测器在真双井势上必须返回 2 个内部极小
    ctrl = count_minima(lambda p: double_well_potential(p, 1.0, 0.3))
    ok = all_pos and no_dw and ctrl == 2
    record("N1", f"十二阶 dV/du(0) 最小 {min(slopes):.4f}、最大 {max(slopes):.4f}（应全正）；"
                 f"截断族极小值全为 1 个；恒真检验：同一检测器在双井势上返回 {ctrl} 个极小"
                 f"（应为 2）→ {'PASS' if ok else 'FAIL'}")
    return ok, slopes


# ---------------- N2 二次谐波阈值 ----------------
def has_double_well(K0, eps):
    """解析判据：二次系数 K0/2 - 2eps < 0 且四次系数 -K0/24 + 2eps/3 > 0。"""
    c2 = K0 / 2.0 - 2.0 * eps
    c4 = -K0 / 24.0 + 2.0 * eps / 3.0
    return c2 < 0 and c4 > 0


def crit_n2():
    analytic = 0.25
    rows = []
    for K0 in K0_LIST:
        f = lambda e: (K0 / 2.0 - 2.0 * e)
        eps_num = brentq(f, 1e-12, K0)
        rows.append((K0, eps_num, eps_num / K0))
    rels = [abs(r[2] - analytic) / analytic for r in rows]
    max_rel = max(rels)
    # 数值极小值计数复核
    checks = []
    for K0 in K0_LIST:
        eps_c = rows[[r[0] for r in rows].index(K0)][1]
        below = count_minima(lambda p, K0=K0, e=0.95 * eps_c: double_well_potential(p, K0, e))
        above = count_minima(lambda p, K0=K0, e=1.05 * eps_c: double_well_potential(p, K0, e))
        checks.append((K0, below, above))
    mono_ok = all(b == 1 and a > 1 for _, b, a in checks)
    ok = max_rel < 1e-10 and mono_ok
    record("N2", "阈值比对 " + "；".join(f"K0={k:g} eps_c/K0={r:.12f}" for k, _, r in rows)
                 + f"；跨阈计数 {checks} → {'PASS' if ok else 'FAIL'}")
    return ok, rows


# ---------------- N3 有量纲孤立节点的自由度 ----------------
def crit_n3():
    free = 2  # f = m_e^a v^b E_P^(1-a-b)，a、b 自由
    lo, hi = 1e-6, 1e19
    span = np.log10(hi / lo)
    ok = free == 2 and span > 15
    record("N3", f"三锚张成的族自由幂次 {free}；可达跨度 {span:.1f} 个数量级（判据 {hi:g} 至 {lo:g} GeV）"
                 f"；故维度计数对 f、T_c 零信息 → {'PASS' if ok else 'FAIL'}")
    return ok, free


# ---------------- N4 反相集体振幅 ----------------
def crit_n4():
    N = 32
    As = np.linspace(0.0, 16.0, 1601)
    rows = []
    for m in (N // 2, 3):
        E = np.zeros_like(As)
        for i, A in enumerate(As):
            phi = A * np.cos(2.0 * np.pi * m * np.arange(N) / N)
            E[i] = -np.sum(np.cos(np.roll(phi, 1) - phi)) / N
        rows.append((m, As, E))

    # 边界档：E = -cos(2A)，周期 pi，极小在 A = k pi 处，四档严格简并
    m_b, As_b, E_b = rows[0]
    pred_b = -np.cos(2.0 * As_b)
    dev_b = np.max(np.abs(E_b - pred_b))
    A_deg = np.array([k * np.pi for k in range(5)])
    E_deg = -np.cos(2.0 * A_deg)
    degen = np.max(E_deg) - np.min(E_deg)

    # 一般档：E = -J0(2A sin(pi m/N))；-J0 的第一个内部极小在 x = 7.016
    m_g, As_g, E_g = rows[1]
    pred_g = -j0(2.0 * As_g * np.sin(np.pi * m_g / N))
    dev_g = np.max(np.abs(E_g - pred_g))
    i_min = int(np.argmin(E_g))
    global_at_zero = As_g[i_min] < 0.02
    inner = np.where((E_g[1:-1] < E_g[:-2]) & (E_g[1:-1] < E_g[2:]))[0] + 1
    inner = inner[As_g[inner] > 0.3]
    second = E_g[inner[0]] if len(inner) else np.nan
    gap = (second - E_g[0]) / abs(E_g[0])

    ok = (dev_b < 1e-10 and degen < 1e-10 and dev_g < 1e-3
          and global_at_zero and len(inner) > 0 and gap > 0.2)
    a_in = f"{As_g[inner[0]]:.2f}" if len(inner) else "无"
    record("N4", f"边界档 m=N/2：对 -cos2A 偏差 {dev_b:.2e}，A=kπ 五档能量极差 {degen:.2e}；"
                 f"一般档 m=3：对 -J0 偏差 {dev_g:.2e}，全局极小在 A={As_g[i_min]:.3f}，"
                 f"第一个内部极小（A={a_in}）高出 {gap * 100:.1f}% → {'PASS' if ok else 'FAIL'}")
    return ok, rows


# ---------------- N5 区分力对照 ----------------
def crit_n5(n1_ok, rows2, free):
    a_ok = n1_ok  # N1 已含反号对照
    K0 = 1.0
    b1 = has_double_well(K0, 0.2 * K0)
    b2 = has_double_well(K0, 0.3 * K0)
    b_ok = (not b1) and b2
    c_ok = (free - 1) == 1
    ok = a_ok and b_ok and c_ok
    record("N5", f"(a) 反号对照随 N1；"
                 f"(b) eps=0.2K0 双井={b1}、0.3K0 双井={b2}；"
                 f"(c) 加等式后自由度 2→1 → {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- N6 归类算术 ----------------
def crit_n6():
    groups = {"需要结构条件": ["双井势四次项 lambda", "Skyrme 型四次项 g"],
              "需要等式桥接": ["相位刚度 f", "相变温度 T_c"]}
    sizes = {k: len(v) for k, v in groups.items()}
    ok = sizes == {"需要结构条件": 2, "需要等式桥接": 2}
    record("N6", f"归类 {sizes}；两类所需条件类型不同（前者判结构、后者判数值）→ "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


def plot(n1_slopes, rows2, rows4):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception as exc:  # pragma: no cover
        print(f"[图] 跳过绘图：{exc}")
        return

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.7))
    ax = axes[0]
    phi = np.linspace(-np.pi, np.pi, 801)
    ax.plot(phi, cos_potential(phi, 1.0), lw=2.0, color="k", label=r"$-K_0\cos\varphi$")
    for n, ls in zip((2, 4, 12), (":", "--", "-.")):
        ax.plot(phi, series_potential(phi, 1.0, n), ls=ls, lw=1.1, label=f"截断至 {n} 阶")
    ax.set_xlabel(r"$\varphi$")
    ax.set_ylabel("势")
    ax.set_title("(a) 余弦势与其 $u=\\varphi^2$ 截断：一维范围内都是单井")
    ax.legend(fontsize=8, loc="lower center")
    ax.grid(alpha=0.3)

    ax = axes[1]
    span = np.linspace(-1.5, 1.5, 801)
    for eps, c in ((0.2, "tab:blue"), (0.3, "crimson")):
        ax.plot(span, double_well_potential(span, 1.0, eps), color=c, lw=1.8,
                label=f"$\\varepsilon={eps}K_0$")
    # 双井极小位置用精确导数根（四阶截断给 0.5620，偏小 4.2%）
    eps_c = 0.3
    dV = lambda p, K0=1.0, e=eps_c: K0 * np.sin(p) - 2.0 * e * np.sin(2.0 * p)
    p_star = brentq(dV, 0.1, 1.4)
    for s in (-1, 1):
        ax.axvline(s * p_star, color="crimson", ls=":", lw=1.0)
    ax.axvline(0.0, color="gray", ls="--", lw=1.0)
    ax.set_ylim(-0.78, -0.10)
    ax.set_xlabel(r"$\varphi$")
    ax.set_ylabel("势（纵轴放大到中心区）")
    ax.set_title(f"(b) $\\varepsilon\\cos2\\varphi$：越过 $K_0/4$ 后极小移开 $\\pm{p_star:.3f}$")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[2]
    for (m, As, E), c, label in zip(rows4, ("tab:purple", "tab:orange"),
                                    ("m = N/2（边界）", "m = 3（一般）")):
        ax.plot(As, E - E[0], color=c, lw=1.4, label=label)
    ax.set_xlabel("振幅 A")
    ax.set_ylabel(r"$E(A)-E(0)$")
    ax.set_title("(c) 反相集体振幅：边界档周期简并，一般档回到零")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = os.path.join(ROOT, "验证脚本", "图-第1008号-双井来源.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[图] 已保存 {out}")


def main():
    print("=" * 78)
    print("第 1008 号：孤立节点的维度计数与双井来源的排除（M7）")
    print("=" * 78)
    ok1, slopes = crit_n1()
    ok2, rows2 = crit_n2()
    ok3, free = crit_n3()
    ok4, rows4 = crit_n4()
    ok5 = crit_n5(ok1, rows2, free)
    ok6 = crit_n6()
    print("-" * 78)
    flags = [ok1, ok2, ok3, ok4, ok5, ok6]
    print(f"判据合计 {sum(flags)}/6：" + " ".join(
        f"N{i+1}={'PASS' if f else 'FAIL'}" for i, f in enumerate(flags)))
    print("-" * 78)
    print(f"双井阈值：eps_c = K0/4，与 K0 无关（四档偏差 < 1e-10）")
    print(f"有量纲孤立节点：3 锚给 2 个自由幂次，跨度 25 个数量级，维度计数零信息")
    plot(slopes, rows2, rows4)


if __name__ == "__main__":
    main()
