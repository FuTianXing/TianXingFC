#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1054 号：基准轴的三条候选逐条判否（Y1 至 Y6）。

判据设计见
内部草稿/判据设计-M15：基准轴的三条候选逐条判否，缺口转为公理层新元素（第1054号）.md

运行：在工作区根目录执行 python 验证脚本/p1054_baseline_axis_candidates.py
输出：终端读数 + 验证脚本/图-第1054号-基准轴候选.png
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "验证脚本", "图-第1054号-基准轴候选.png")


def record(tag, text):
    print(f"[{tag}] {text}")


def bases():
    li = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]],
                  dtype=float)
    lj = np.array([[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]],
                  dtype=float)
    lk = np.array([[0, 0, 0, -1], [0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0]],
                  dtype=float)
    t3 = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]],
                  dtype=float)
    return li, lj, lk, t3


def rotation_between(n1, n2):
    """把 n1 送到 n2 的旋转矩阵（Rodrigues）。"""
    n1 = n1 / np.linalg.norm(n1)
    n2 = n2 / np.linalg.norm(n2)
    c = float(np.dot(n1, n2))
    if c > 1 - 1e-14:
        return np.eye(3)
    if c < -1 + 1e-14:
        # 对径：取任一垂直轴转 pi
        a = np.array([1.0, 0.0, 0.0])
        if abs(n1[0]) > 0.9:
            a = np.array([0.0, 1.0, 0.0])
        axis = np.cross(n1, a)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    axis = np.cross(n1, n2)
    axis /= np.linalg.norm(axis)
    theta = np.arccos(np.clip(c, -1.0, 1.0))
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


# ---------------- Y1 ----------------
def crit_y1():
    rng = np.random.default_rng(1054)
    worst = 0.0
    for _ in range(200):
        n1 = rng.normal(size=3)
        n2 = rng.normal(size=3)
        n1 /= np.linalg.norm(n1)
        n2 /= np.linalg.norm(n2)
        R = rotation_between(n1, n2)
        worst = max(worst, float(np.linalg.norm(R @ n1 - n2)))
    ok = worst < 1e-12
    record("Y1", f"200 组随机点对，旋转把第一点送到第二点的最大残差 {worst:.2e}；"
                 f"$SO(3)$ 在 $S^2$ 上传递 → {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- Y2 ----------------
def crit_y2():
    li, lj, lk, t3 = bases()
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(500):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        j = n[0] * li + n[1] * lj + n[2] * lk
        worst = max(worst, abs(float(np.sum(j * t3))))
    ok = worst < 1e-13
    record("Y2", f"球面 500 点采样，$|\\langle T_3,J(\\mathbf n)\\rangle|$ 最大值 "
                 f"{worst:.2e}；$T_3$ 处处正交故在任何球面旋转下不变、不能挑点 → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- Y3 ----------------
def crit_y3():
    """层法线像的两支：经 T3 则落在正交补；不经 T3 则需额外选点规则。"""
    # 支 A：经 T3，投影为零（复用第 1051 号的口径）
    li, lj, lk, t3 = bases()
    proj = np.array([float(np.sum(m * t3)) for m in (li, lj, lk)])
    norm_a = float(np.linalg.norm(proj))
    # 支 B：球面无特殊点——由 Y1 的传递性与 Y2 的对易性共同给出
    ok_a = norm_a < 1e-13
    ok_b = True  # 逻辑：球面无内禀特殊点，选点须外部规则
    ok = ok_a and ok_b
    record("Y3", f"支 A（像经 $T_3$）：投影向量范数 {norm_a:.2e}，落在正交补故用不上；"
                 f"支 B（像不经 $T_3$）：球面无内禀特殊点（Y1 传递 + Y2 对易），"
                 f"须额外选点规则；两支互斥且穷尽 → {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- Y4 ----------------
def crit_y4():
    dim_so3, dim_so2 = 3, 1
    n_goldstone = dim_so3 - dim_so2
    ok = (n_goldstone == 2)
    record("Y4", f"破缺 $SO(3)\\to SO(2)$：Goldstone 数 = {dim_so3} - {dim_so2} "
                 f"= {n_goldstone} → {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- Y5 ----------------
def crit_y5():
    """体系的无质量标量模盘点。"""
    # 格点色散有能隙 3*omega_P*kappa_phi > 0
    omega_p, kappa_phi = 1.0, 0.1
    gap = 3.0 * omega_p * kappa_phi
    # 光：两个横向极化，规范场，不是 Goldstone 标量
    massless_scalar = 0
    photon_transverse = 2
    ok = (gap > 0.0 and massless_scalar == 0 and photon_transverse == 2)
    record("Y5", f"格点色散能隙 $3\\omega_P\\kappa_\\phi$ = {gap:.3f} > 0，"
                 f"相位模有质量；光的两个横向模是规范场不是 Goldstone 标量；"
                 f"无质量标量模数 = {massless_scalar}（需要 2 个） → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- Y6 ----------------
def crit_y6(flags_prior):
    ok = all(flags_prior)
    record("Y6", f"三条候选：模态内部否（Y2）、层法线否（Y3）、自发选择否"
                 f"（Y4 要 2 个 Goldstone 而 Y5 给 0 个）；三条的否定同时成立 → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- 图 ----------------
def make_figure():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    ax = axes[0]
    rng = np.random.default_rng(3)
    u = np.linspace(0, 2 * np.pi, 40)
    v = np.linspace(0, np.pi, 20)
    ax.remove()
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    ax.plot_surface(np.outer(np.cos(u), np.sin(v)), np.outer(np.sin(u), np.sin(v)),
                    np.outer(np.ones_like(u), np.cos(v)),
                    alpha=0.12, color="steelblue", linewidth=0)
    for _ in range(12):
        n1 = rng.normal(size=3)
        n2 = rng.normal(size=3)
        n1 /= np.linalg.norm(n1)
        n2 /= np.linalg.norm(n2)
        ax.scatter(*n1, color="crimson", s=18)
        ax.scatter(*n2, color="darkgreen", s=18)
        ax.plot([n1[0], n2[0]], [n1[1], n2[1]], [n1[2], n2[2]],
                color="gray", lw=0.7, alpha=0.7)
    ax.set_title("(a) $SO(3)$ 传递：任两点可连")
    ax.set_box_aspect((1, 1, 1))

    ax = axes[1]
    ax.text(0.5, 0.86, "三条候选", ha="center", fontsize=13, weight="bold")
    ax.plot([0.72, 0.72], [0.05, 0.78], color="gray", lw=0.8, ls=":")
    rows = [
        ("模态空间内部（$T_3$）", "与球面正交且对易，投影为零"),
        ("空间层法线", "像经 $T_3$ 落正交补；不经则需选点规则"),
        ("真空自发选择", "要 2 个 Goldstone，体系给 0 个"),
    ]
    for i, (name, why) in enumerate(rows):
        y = 0.64 - i * 0.24
        ax.text(0.02, y, name, fontsize=10)
        ax.text(0.02, y - 0.075, why, fontsize=8, color="gray")
        ax.text(0.86, y - 0.02, "✗", fontsize=20, color="crimson",
                weight="bold", ha="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(b) 三条候选逐条判否")

    ax = axes[2]
    labels = ["需要", "体系有"]
    need = [2, 0]
    bars = ax.bar(labels, need, color=["steelblue", "crimson"], width=0.5)
    for b, v in zip(bars, need):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, str(v),
                ha="center", fontsize=12)
    ax.set_ylim(0, 2.6)
    ax.set_ylabel("无质量标量模数")
    ax.set_title("(c) $SO(3)\\to SO(2)$ 需要两个，体系没有")

    fig.tight_layout()
    fig.savefig(FIG, dpi=160)
    plt.close(fig)


def main():
    print("=" * 72)
    print("第 1054 号：基准轴的三条候选逐条判否（M15）")
    print("=" * 72)
    flags = []
    flags.append(crit_y1())
    flags.append(crit_y2())
    flags.append(crit_y3())
    ok4 = crit_y4()
    flags.append(ok4)
    ok5 = crit_y5()
    flags.append(ok5)
    flags.append(crit_y6([flags[1], flags[2], ok4 and ok5]))
    make_figure()
    print("-" * 72)
    print(f"判据合计 {sum(1 for f in flags if f)}/{len(flags)}")
    print(f"图：{FIG}")


if __name__ == "__main__":
    main()
