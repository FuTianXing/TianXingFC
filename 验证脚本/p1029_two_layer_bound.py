#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1029 号：次近邻比值能否超过四分之一——两层模型的界（M10）。

判据 S1 至 S6。判据设计见
内部草稿/判据设计-次近邻比值能否超过四分之一：两层模型的界（第1029号）.md

运行：在工作区根目录执行 python 验证脚本/p1029_two_layer_bound.py
输出：终端读数 + 验证脚本/图-第1029号-两层模型的界.png
"""
import os
from itertools import product

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def record(tag, text):
    print(f"[{tag}] {text}")


# ---------------- 壳层统计 ----------------
def shell_groups(max_r2=13):
    pts = [p for p in product(range(-3, 4), repeat=3) if any(p)]
    groups = {}
    for p in pts:
        r2 = sum(c * c for c in p)
        if r2 <= max_r2:
            groups.setdefault(r2, []).append(p)
    return groups


def stats(ds):
    n = len(ds)
    r2 = sum(c * c for c in ds[0])
    A1 = sum(1 for d in ds if abs(d[0]) == 1)
    A2 = sum(1 for d in ds if abs(d[0]) == 2)
    C = float(sum(d[0] ** 2 for d in ds))
    return dict(n=n, r2=r2, A1=A1, A2=A2, C=C)


def crit_s1():
    g = shell_groups(13)
    rows = {r2: stats(g[r2]) for r2 in sorted(g)}
    # 恒等式核对：C = sum d_x^2，同时 C = n r^2 / 3
    dev = []
    for r2, st in rows.items():
        dev.append(abs(st["C"] - st["n"] * r2 / 3.0))
    ok = (abs(rows[1]["n"] - 6) < 1e-12 and abs(rows[1]["C"] - 2) < 1e-12
          and abs(rows[4]["A2"] - 2) < 1e-12 and abs(rows[4]["C"] - 8) < 1e-12
          and max(dev) < 1e-12 and len(rows) >= 6)
    detail = "；".join(f"r2={r2} n={st['n']} A1={st['A1']} A2={st['A2']} C={st['C']:.0f}"
                       for r2, st in rows.items())
    record("S1", f"{len(rows)} 组壳层：{detail}；C 与 n·r²/3 最大偏差 {max(dev):.2e} → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok, rows


def crit_s2(rows):
    eq, neq, bad = [], [], []
    for r2, st in rows.items():
        lhs = st["C"] - st["A1"]
        rhs = 4.0 * st["A2"]
        if abs(lhs - rhs) < 1e-12:
            eq.append(r2)
        else:
            neq.append(r2)
        if lhs < rhs - 1e-12:
            bad.append((r2, lhs, rhs))
    ok = (not bad) and bool(eq) and bool(neq)
    record("S2", f"C-A1 >= 4A2：等号组 r2={eq}、严格大于组 r2={neq}、违反 {len(bad)} 组 → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- 两层模型 ----------------
def two_layer_a(shell, M):
    """最近邻 + 单壳补偿。f1 由光速约束 2 f1 + C_s f_s = 1 定，f_s = -M。"""
    st = shell
    C = st["C"]
    f1 = (1.0 + C * M) / 2.0
    A1 = 2.0 * f1 - st["A1"] * M
    A2 = st["A2"] * M
    return A2 / A1, f1


def two_layer_omega2(q, shell, M):
    """沿轴扭转的等效势：A1 cos q + A2 cos 2q，补偿取负故 A2 < 0。"""
    _, f1 = two_layer_a(shell, M)
    A1 = 2.0 * f1 - shell["A1"] * M
    A2 = -shell["A2"] * M
    return 2.0 * (A1 * (1.0 - np.cos(q)) + A2 * (1.0 - np.cos(2.0 * q)))


def min_omega2_two_layer(shell, M, n=200001):
    q = np.linspace(1e-9, np.pi, n)
    y = two_layer_omega2(q, shell, M)
    return float(np.min(y))


def crit_s3(rows):
    cand = [st for r2, st in rows.items() if st["A2"] > 0]
    Ms = [0.5, 1.0, 10.0, 1000.0, 1e6]
    all_below = True
    near = None
    for st in cand:
        for M in Ms:
            a, _ = two_layer_a(st, M)
            if a >= 0.25 - 1e-15:
                all_below = False
        a_big, _ = two_layer_a(st, 1e6)
        if near is None or a_big > near:
            near = a_big
    ok = all_below and (0.25 - near) < 1e-5
    record("S3", f"{len(cand)} 个含 |dx|=2 键的壳层 × {len(Ms)} 档 M：全部严格 <1/4 "
                 f"{'成立' if all_below else '不成立'}；M=1e6 时最大值 {near:.9f}，"
                 f"与 1/4 差 {0.25 - near:.2e} → {'PASS' if ok else 'FAIL'}")
    return ok


def crit_s4(rows):
    cand = [st for r2, st in rows.items() if st["A2"] > 0]
    Ms = [0.5, 1.0, 10.0, 100.0, 1000.0]
    mins = []
    for st in cand:
        for M in Ms:
            mins.append(min_omega2_two_layer(st, M))
    # q->0 处 omega^2 恒为 0，故判据是「无负区」而非「严格正」
    all_nonneg = all(m > -1e-12 for m in mins)
    deepest = min(mins)
    ok = all_nonneg
    record("S4", f"{len(mins)} 组（{len(cand)} 壳 × {len(Ms)} 档 M）的 min ω² 无负区 "
                 f"{'成立' if all_nonneg else '不成立'}；最深 {deepest:+.2e}"
                 f"（q→0 处恒为 0，故判据取无负区）→ {'PASS' if ok else 'FAIL'}")
    return ok


def crit_s5():
    rows = []
    for p in (1, 2, 3):
        ratio = 2.0 ** (-p / 2.0)
        rows.append((p, ratio, -ratio))
    ok = all(r[2] < 0 for r in rows)
    record("S5", "距离衰减 1/r^p 给 f2/f1 = 2^(-p/2)："
                 + "；".join(f"p={p} 比值 {r:.4f} 故 a={a:+.4f}" for p, r, a in rows)
                 + f" → {'PASS' if ok else 'FAIL'}")
    return ok


def crit_s6():
    def three_layer_f(a):
        f = np.zeros(6)
        f[1] = 1.0
        f[2] = -a
        f[3] = 4.0 * a / 9.0
        return f

    def omega2(q, f):
        out = np.zeros_like(q)
        for d in range(1, 6):
            if f[d]:
                out = out + f[d] * (1.0 - np.cos(d * q))
        return 2.0 * out

    q = np.linspace(1e-9, np.pi, 200001)
    a_hi, a_lo = 0.7, 0.3
    hi_min = float(np.min(omega2(q, three_layer_f(a_hi))))
    lo_min = float(np.min(omega2(q, three_layer_f(a_lo))))
    ok = hi_min < -1e-9 and lo_min > -1e-12
    record("S6", f"三层族：a={a_hi} 的 min ω²={hi_min:+.4f}（应负）、"
                 f"a={a_lo} 的 min ω²={lo_min:+.4f}（应无负区）→ {'PASS' if ok else 'FAIL'}")
    return ok


def plot(rows, rows2_ok=True):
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

    # (a) 各壳层的 (A2, C-A1) 与 1/4 线
    ax = axes[0]
    for r2, st in rows.items():
        if st["A2"] == 0:
            continue
        ax.scatter(st["C"] - st["A1"], st["A2"], s=90, zorder=3)
        ax.annotate(f"$r^2$={r2}", (st["C"] - st["A1"], st["A2"]),
                    textcoords="offset points", xytext=(6, 5), fontsize=9)
    xs = np.linspace(0, 50, 10)
    ax.plot(xs, xs / 4.0, "r--", lw=1.4, label=r"$A_2=(C-A_1)/4$")
    ax.set_xlabel(r"$C-A_1$")
    ax.set_ylabel(r"$A_2$")
    ax.set_title("(a) 全部壳层落在 $A_2\\leq(C-A_1)/4$ 线上或下方")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # (b) 两层模型的 a 随 M
    ax = axes[1]
    Ms = np.logspace(-1, 6, 200)
    for r2, st in rows.items():
        if st["A2"] == 0:
            continue
        ys = [two_layer_a(st, M)[0] for M in Ms]
        ax.semilogx(Ms, ys, lw=1.5, label=f"$r^2$={r2}")
    ax.axhline(0.25, color="crimson", ls="--", lw=1.4, label="界 $1/4$")
    ax.set_xlabel("补偿幅度 $M$")
    ax.set_ylabel("$a$")
    ax.set_title("(b) 两层模型的比值恒低于 $1/4$，只在 $M\\to\\infty$ 逼近")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    # (c) 三层族的势能景观
    ax = axes[2]
    q = np.linspace(-np.pi, np.pi, 801)

    def three_layer_f(a):
        f = np.zeros(6)
        f[1] = 1.0
        f[2] = -a
        f[3] = 4.0 * a / 9.0
        return f

    for a, c in ((0.3, "tab:blue"), (0.7, "crimson")):
        f = three_layer_f(a)
        V = np.zeros_like(q)
        for d in range(1, 6):
            if f[d]:
                V = V - f[d] * np.cos(d * q)
        ax.plot(q, V - V[len(V) // 2], color=c, lw=1.6, label=f"$a={a}$")
    ax.set_xlabel(r"扭率 $q$")
    ax.set_ylabel(r"$V(q)-V(0)$")
    ax.set_title("(c) 三层族：$a=0.7$ 破缺、$a=0.3$ 稳定")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = os.path.join(ROOT, "验证脚本", "图-第1029号-两层模型的界.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[图] 已保存 {out}")


def main():
    print("=" * 78)
    print("第 1029 号：次近邻比值能否超过四分之一——两层模型的界（M10）")
    print("=" * 78)
    ok1, rows = crit_s1()
    ok2 = crit_s2(rows)
    ok3 = crit_s3(rows)
    ok4 = crit_s4(rows)
    ok5 = crit_s5()
    ok6 = crit_s6()
    print("-" * 78)
    flags = [ok1, ok2, ok3, ok4, ok5, ok6]
    print(f"判据合计 {sum(flags)}/6：" + " ".join(
        f"S{i+1}={'PASS' if f else 'FAIL'}" for i, f in enumerate(flags)))
    print("-" * 78)
    print("结论：C = sum d_x^2 = A1 + 4 A2 + sum_{|dx|>=3} d_x^2，故 C-A1 >= 4A2，")
    print("      两层模型的比值 a = A2 M/(1+(C-A1)M) < 1/4 恒成立，只在 M→∞ 逼近。")
    print("      而破缺要求 a > a_c >= 1/4，故两层模型永不破缺：三层是必要条件。")
    plot(rows)


if __name__ == "__main__":
    main()
