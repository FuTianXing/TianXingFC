#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1021 号：补偿比例的决定——光速约束面上 a_c 的下界（M9）。

判据 Q1 至 Q6。判据设计见
内部草稿/判据设计-补偿比例的决定：光速约束面上ac的下界（第1021号）.md

运行：在工作区根目录执行 python 验证脚本/p1021_lower_bound.py
输出：终端读数 + 验证脚本/图-第1021号-补偿距离与阈值.png
"""
import os

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D_MAX = 220
N_GRID = 60001


def record(tag, text):
    print(f"[{tag}] {text}")


# ---------------- 族与色散 ----------------
def family_D(D, a):
    """f(1)=1、f(2)=-a、f(D)=4a/D^2（正补偿）。"""
    f = np.zeros(D_MAX + 1)
    f[1] = 1.0
    f[2] = -a
    if D >= 3:
        f[D] += 4.0 * a / D ** 2
    return f


def two_term(a):
    f = np.zeros(D_MAX + 1)
    f[1] = 1.0
    f[2] = -a
    return f


def signed(a, M, D1=3, D2=4):
    """f(1)=1、f(2)=-a、f(D1)=-M、f(D2)=N，其中 N 补足约束。"""
    f = np.zeros(D_MAX + 1)
    f[1] = 1.0
    f[2] = -a
    f[D1] = -M
    f[D2] = (4.0 * a + M * D1 ** 2) / D2 ** 2
    return f


def omega2(q, f):
    """omega^2(q) = 2 sum_d f(d)(1-cos dq)。"""
    q = np.asarray(q, dtype=float)
    out = np.zeros_like(q)
    nz = np.nonzero(f)[0]
    for d in nz:
        out = out + f[d] * (1.0 - np.cos(d * q))
    return 2.0 * out


def light_speed_sum(f):
    return float(sum(f[d] * d ** 2 for d in np.nonzero(f)[0]))


def min_omega2(f, n=N_GRID):
    q = np.linspace(1e-9, np.pi, n)
    y = omega2(q, f)
    i = int(np.argmin(y))
    # 在网格极小附近做一次局部细化
    lo = max(q[max(i - 1, 0)], 1e-9)
    hi = q[min(i + 1, n - 1)]
    if hi > lo:
        r = minimize_scalar(lambda x: omega2(np.array([x]), f)[0],
                            bounds=(lo, hi), method="bounded",
                            options={"xatol": 1e-14})
        if r.fun < y[i]:
            return float(r.fun), float(r.x)
    return float(y[i]), float(q[i])


def is_stable(f, tol=1e-12):
    m, _ = min_omega2(f)
    return m > -tol


def critical_a(f_of_a, lo=0.05, hi=3.0, iters=90):
    """二分：找使 min omega^2 归零的 a。f_of_a(a) 返回 f。"""
    if is_stable(f_of_a(lo)):
        pass
    else:
        return lo
    if not is_stable(f_of_a(hi)):
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if is_stable(f_of_a(mid)):
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    return float("nan")


# ---------------- Q1 双项极限 ----------------
def crit_q1():
    a_c = critical_a(two_term)
    # 解析：u=cos q，极小条件 u=1/(4a)；a=1/4 时 u=1 退化到 q=0
    m, qstar = min_omega2(two_term(0.25 + 1e-6))
    ok = abs(a_c - 0.25) < 1e-6
    record("Q1", f"双项势阈值数值 {a_c:.12f} 对解析 0.25，偏差 {abs(a_c - 0.25):.2e}"
                 f"（容差 1e-6 来自 sqrt(机器精度) 的定位下限）；"
                 f"略超阈值时极小在 q={qstar:.4f}（趋 0，阈值处退化）→ {'PASS' if ok else 'FAIL'}")
    return ok, a_c


# ---------------- Q2 补偿距离扫描 ----------------
def crit_q2():
    Ds = [3, 4, 5, 6, 8, 10, 15, 20, 30, 50]
    rows = []
    for D in Ds:
        a_c = critical_a(lambda a, D=D: family_D(D, a))
        rows.append((D, a_c, light_speed_sum(family_D(D, 0.3))))
    above = all(r[1] > 0.25 + 1e-9 for r in rows)
    mono = all(rows[i][1] > rows[i + 1][1] for i in range(len(rows) - 1))
    ls_ok = all(abs(r[2] - 1.0) < 1e-12 for r in rows)
    ok = above and mono and ls_ok
    record("Q2", "补偿距离扫描 " + "；".join(f"D={d} a_c={v:.5f}" for d, v, _ in rows)
                 + f"；全部>1/4 {'成立' if above else '不成立'}、单调下降 {'成立' if mono else '不成立'}、"
                   f"约束满足 {'成立' if ls_ok else '不成立'} → {'PASS' if ok else 'FAIL'}")
    return ok, rows


# ---------------- Q3 收敛律 ----------------
def crit_q3(rows):
    """解析：最优点落在 Dq≈2π（补偿项为零处），余下 -2εq²+q⁴/8=0 给 a_c-1/4=π²/(4D²)。"""
    use = [(D, a_c) for D, a_c, _ in rows if D >= 8]
    Ds = np.log(np.array([r[0] for r in use], dtype=float))
    ys = np.log(np.array([r[1] - 0.25 for r in use], dtype=float))
    coef = np.polyfit(Ds, ys, 1)
    slope, intercept = coef[0], coef[1]
    resid = np.max(np.abs(np.polyval(coef, Ds) - ys))
    const_fit = float(np.exp(intercept))
    const_ana = float(np.pi ** 2 / 4.0)
    rel = abs(const_fit - const_ana) / const_ana
    ok = -2.2 <= slope <= -1.8 and rel < 0.05 and resid < 0.1
    record("Q3", f"D>=8 档 log(a_c-1/4) 对 log D 的斜率 {slope:.3f}（期望 -2）、"
                 f"拟合常数 {const_fit:.4f} 对解析 π²/4={const_ana:.4f}（相对差 {rel * 100:.2f}%）、"
                 f"最大残差 {resid:.3f} → {'PASS' if ok else 'FAIL'}")
    return ok, slope, const_fit


# ---------------- Q4 下确界 ----------------
def crit_q4():
    rows = []
    for D in (80, 120, 160, 200):
        a_c = critical_a(lambda a, D=D: family_D(D, a))
        rows.append((D, a_c, a_c - 0.25))
    mono = all(rows[i][2] > rows[i + 1][2] for i in range(len(rows) - 1))
    small = rows[-1][2] < 1e-2
    ok = mono and small
    record("Q4", "大距离档 " + "；".join(f"D={D} a_c-1/4={g:.2e}" for D, _, g in rows)
                 + f"；单调趋零 {'成立' if mono else '不成立'}、D=200 处 <1e-2 "
                   f"{'成立' if small else '不成立'} → {'PASS' if ok else 'FAIL'}")
    return ok, rows


# ---------------- Q5 有符号补偿的边界 ----------------
def crit_q5():
    a = 0.05
    rows = []
    for M in (0.5, 0.9, 1.1, 2.0, 5.0):
        f = signed(a, M)
        m, qstar = min_omega2(f)
        rows.append((M, light_speed_sum(f), m, qstar))
    broke = [r for r in rows if r[2] < -1e-9]
    # 分离判据：破缺点是远离原点的深阱，不是第 1008 号讨论的浅双井
    deep = all(r[3] > 1.0 for r in broke)
    ok = len(broke) >= 2 and deep and all(abs(r[1] - 1.0) < 1e-12 for r in rows)
    detail = "；".join(f"M={M} min ω²={m:+.4f} at q={q:.3f}" for M, _, m, q in rows)
    record("Q5", f"有符号反例（a={a}，$16N-9M=4a$）：{detail}；"
                 f"破缺 {len(broke)} 档且失稳点全在 q>1.0（深阱，非浅双井）→ "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok, rows


# ---------------- Q6 区分力对照 ----------------
def crit_q6(rows2):
    d3 = [r for r in rows2 if r[0] == 3][0][1]
    a_ok = abs(d3 - 0.64) < 0.01
    f_neg = family_D(3, 0.3)
    f_neg[3] = -4.0 * 0.3 / 9.0
    b_ok = abs(light_speed_sum(f_neg) - 1.0) > 0.1
    c_ok = all(is_stable(family_D(D, 0.2)) for D in (3, 10, 50, 200))
    ok = a_ok and b_ok and c_ok
    record("Q6", f"(a) D=3 复现第 1012 号的 0.6400：读数 {d3:.5f}；"
                 f"(b) 补偿符号取反后 Σ={light_speed_sum(f_neg):.4f}（应偏离 1）；"
                 f"(c) a=0.2 在四个 D 下全稳定 → {'PASS' if ok else 'FAIL'}")
    return ok


def plot(rows2, rows4):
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
    Ds = [r[0] for r in rows2]
    a_cs = [r[1] for r in rows2]
    ax.plot(Ds, a_cs, "o-", color="tab:blue", label="正补偿族 $a_c(D)$")
    ax.axhline(0.25, color="crimson", ls="--", lw=1.4, label="下界 $1/4$（第 1008 号阈值）")
    ax.axhline(0.64, color="gray", ls=":", lw=1.0, label="第 795 号族 $0.6400$")
    ax.set_xlabel("补偿距离 $D$")
    ax.set_ylabel("$a_c$")
    ax.set_title("(a) 补偿越远，阈值越接近 $1/4$")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    use = [(D, a) for D, a in zip(Ds, a_cs) if D >= 8]
    ax.loglog([u[0] for u in use], [u[1] - 0.25 for u in use], "o-", color="tab:green",
              label="数值 $a_c-1/4$")
    ref = np.array([u[0] for u in use], dtype=float)
    ax.loglog(ref, 2.4674 / ref ** 2, "k--", lw=1.0, label=r"解析 $\pi^2/(4D^2)$")
    ax.set_xlabel("补偿距离 $D$")
    ax.set_ylabel(r"$a_c-1/4$")
    ax.set_title(r"(b) 收敛律：$a_c-1/4=\pi^2/(4D^2)$")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")

    ax = axes[2]
    q = np.linspace(1e-6, np.pi, 4001)
    for M, c in ((0.9, "tab:blue"), (1.1, "tab:red"), (2.0, "tab:purple")):
        f = signed(0.05, M)
        ax.plot(q, omega2(q, f), color=c, lw=1.5, label=f"$M={M}$")
    ax.axhline(0.0, color="k", ls=":", lw=0.9)
    ax.set_xlabel("$q$")
    ax.set_ylabel(r"$\omega^2(q)$")
    ax.set_title("(c) 有符号补偿：$M>1$ 时深阱出现在 $q\\approx1.2$")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = os.path.join(ROOT, "验证脚本", "图-第1021号-补偿距离与阈值.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[图] 已保存 {out}")


def main():
    print("=" * 78)
    print("第 1021 号：补偿比例的决定——光速约束面上 a_c 的下界（M9）")
    print("=" * 78)
    ok1, a1 = crit_q1()
    ok2, rows2 = crit_q2()
    ok3, slope, const_fit = crit_q3(rows2)
    ok4, rows4 = crit_q4()
    ok5, rows5 = crit_q5()
    ok6 = crit_q6(rows2)
    print("-" * 78)
    flags = [ok1, ok2, ok3, ok4, ok5, ok6]
    print(f"判据合计 {sum(flags)}/6：" + " ".join(
        f"Q{i+1}={'PASS' if f else 'FAIL'}" for i, f in enumerate(flags)))
    print("-" * 78)
    print("结论：正补偿下 a_c 的下确界 = 1/4，与第 1008 号阈值重合；有限 D 只能更高，")
    print("      a_c-1/4 = π²/(4D²)。有符号补偿可破此界，但失稳点是远离原点的深阱，")
    print("      不是第 1008 号讨论的浅双井。")
    plot(rows2, rows4)


if __name__ == "__main__":
    main()
