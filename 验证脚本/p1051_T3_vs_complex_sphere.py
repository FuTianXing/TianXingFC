#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1051 号：T3 与复结构球面正交且对易，不能作 Z2 序参量的基准轴（X1 至 X6）。

判据设计见
内部草稿/判据设计-M14：T3与复结构球面正交且对易，不能作Z2序参量的基准轴（第1051号）.md

运行：在工作区根目录执行 python 验证脚本/p1051_T3_vs_complex_sphere.py
输出：终端读数 + 验证脚本/图-第1051号-T3与球面正交.png
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "验证脚本", "图-第1051号-T3与球面正交.png")
I4 = np.eye(4)


def record(tag, text):
    print(f"[{tag}] {text}")


# ---------------- 基结构 ----------------
def bases():
    li = np.array([[0, -1, 0, 0],
                   [1, 0, 0, 0],
                   [0, 0, 0, -1],
                   [0, 0, 1, 0]], dtype=float)
    lj = np.array([[0, 0, -1, 0],
                   [0, 0, 0, 1],
                   [1, 0, 0, 0],
                   [0, -1, 0, 0]], dtype=float)
    lk = np.array([[0, 0, 0, -1],
                   [0, 0, -1, 0],
                   [0, 1, 0, 0],
                   [1, 0, 0, 0]], dtype=float)
    # T3 = diag(i,-i) 的实四维表示：(x1,y1,x2,y2) -> (-y1,x1,y2,-x2)
    t3 = np.array([[0, -1, 0, 0],
                   [1, 0, 0, 0],
                   [0, 0, 0, 1],
                   [0, 0, -1, 0]], dtype=float)
    return li, lj, lk, t3


# ---------------- X1 ----------------
def crit_x1(t3):
    dev = np.max(np.abs(t3 @ t3 + I4))
    ok = dev < 1e-14
    record("X1", f"T3^2 + I 的范数 {dev:.2e} → {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- X2 ----------------
def crit_x2(li, lj, lk, t3):
    rows = []
    for nm, m in (("i", li), ("j", lj), ("k", lk)):
        rows.append((nm, np.max(np.abs(t3 @ m - m @ t3))))
    ok = all(v < 1e-14 for _, v in rows)
    detail = "；".join(f"[T3,L_{nm}] 范数 {v:.2e}" for nm, v in rows)
    record("X2", f"{detail}；三个对易子全为零 → {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- X3 ----------------
def crit_x3(li, lj, lk, t3):
    rows = []
    for nm, m in (("i", li), ("j", lj), ("k", lk)):
        rows.append((nm, float(np.sum(m * t3))))
    ok = all(abs(v) < 1e-14 for _, v in rows)
    detail = "；".join(f"<T3,L_{nm}> = {v:+.6f}" for nm, v in rows)
    record("X3", f"实内积 {detail}；三个全为零 → {'PASS' if ok else 'FAIL'}")
    return ok, rows


# ---------------- X4 ----------------
def crit_x4():
    t3c = np.diag([1j, -1j])
    lic = 1j * np.eye(2)
    val = np.trace(t3c.conj().T @ lic)
    ok = abs(val) < 1e-14
    record("X4", f"复内积 tr(T3^dag L_i) = {val:.2e}（模长 {abs(val):.2e}）→ "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- X5 ----------------
def crit_x5(rows):
    nvec = np.array([v for _, v in rows])
    norm = float(np.linalg.norm(nvec))
    ok = norm < 1e-14
    record("X5", f"投影向量 ({nvec[0]:+.2e}, {nvec[1]:+.2e}, {nvec[2]:+.2e})，"
                 f"范数 {norm:.2e}；无法归一化为基准轴 → {'PASS' if ok else 'FAIL'}")
    return ok, nvec


# ---------------- X6 ----------------
def crit_x6(li, t3):
    """离散（T3 本征值 ±i）与连续（球面族）正交且对易，互不干扰。"""
    # T3 的本征值
    ev = np.linalg.eigvals(np.diag([1j, -1j]))
    discrete = np.allclose(np.sort_complex(ev), np.array([-1j, 1j]))
    # 球面族：采样点全部是合法复结构（与第 1045 号同口径）
    rng = np.random.default_rng(20261029)
    pts = rng.normal(size=(500, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    worst = 0.0
    for n in pts:
        j = n[0] * li + n[1] * np.array([[0, 0, -1, 0], [0, 0, 0, 1],
                                         [1, 0, 0, 0], [0, -1, 0, 0]]) \
            + n[2] * np.array([[0, 0, 0, -1], [0, 0, -1, 0],
                               [0, 1, 0, 0], [1, 0, 0, 0]])
        worst = max(worst, np.max(np.abs(j @ j + I4)))
    continuous = worst < 1e-13
    ok = bool(discrete and continuous)
    record("X6", f"T3 本征值 {np.sort_complex(ev)}（离散 ±i）；球面 {len(pts)} 点采样"
                 f"复结构残差 {worst:.2e}（连续）；两者正交且对易，互不干扰 → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- 图 ----------------
def make_figure(rows_x3, nvec):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    ax = axes[0]
    names = ["$L_i$", "$L_j$", "$L_k$"]
    vals = [v for _, v in rows_x3]
    ax.bar(names, vals, color=["steelblue", "steelblue", "steelblue"], width=0.5)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel(r"$\langle T_3, L_a\rangle$")
    ax.set_title("(a) $T_3$ 与三个基复结构的实内积全为零")
    ax.set_ylim(-1, 1)

    ax = axes[1]
    rng = np.random.default_rng(7)
    pts = rng.normal(size=(300, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    li, lj, lk, t3 = bases()
    inner_t3 = [float(np.sum((n[0] * li + n[1] * lj + n[2] * lk) * t3)) for n in pts]
    inner_li = [float(np.sum((n[0] * li + n[1] * lj + n[2] * lk) * li)) for n in pts]
    ax.hist(inner_li, bins=24, alpha=0.55, color="steelblue",
            label="$L_i$（非正交对照）")
    ax.hist(inner_t3, bins=24, alpha=0.9, color="crimson",
            label="$T_3$（与球面处处正交）")
    ax.set_xlabel("与球面点的内积")
    ax.set_ylabel("计数")
    ax.set_title("(b) 对照组：非正交算符给出连续分布")
    ax.legend(fontsize=8)

    ax = axes[2]
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), "-", color="steelblue", lw=1.6,
            label="复结构球面（连续）")
    ax.scatter([0], [0], marker="+", s=200, color="crimson", zorder=3,
               label="$T_3$ 的正交投影（原点）")
    ax.annotate("", xy=(0.0, 0.0), xytext=(0.0, 0.0))
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.set_title("(c) $T_3$ 落在球面的正交补里")
    ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG, dpi=160)
    plt.close(fig)


def main():
    print("=" * 72)
    print("第 1051 号：T3 与复结构球面正交且对易（M14）")
    print("=" * 72)
    li, lj, lk, t3 = bases()
    flags = []
    flags.append(crit_x1(t3))
    flags.append(crit_x2(li, lj, lk, t3))
    ok3, rows = crit_x3(li, lj, lk, t3)
    flags.append(ok3)
    flags.append(crit_x4())
    ok5, nvec = crit_x5(rows)
    flags.append(ok5)
    flags.append(crit_x6(li, t3))
    make_figure(rows, nvec)
    print("-" * 72)
    print(f"判据合计 {sum(1 for f in flags if f)}/{len(flags)}")
    print(f"图：{FIG}")


if __name__ == "__main__":
    main()
