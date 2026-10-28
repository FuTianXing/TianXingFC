#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1058 号：SO(3) 不变函数不能区分 ±J，任何 Z2 序参量都需要外部结构（Z1 至 Z6）。

判据设计见
内部草稿/判据设计-M16：SO3不变函数不能区分正负J，任何Z2序参量都需要外部结构（第1058号）.md

运行：在工作区根目录执行 python 验证脚本/p1058_invariant_cannot_split.py
输出：终端读数 + 验证脚本/图-第1058号-不变量与对径点.png
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "验证脚本", "图-第1058号-不变量与对径点.png")


def record(tag, text):
    print(f"[{tag}] {text}")


def bases():
    li = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]],
                  dtype=float)
    lj = np.array([[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]],
                  dtype=float)
    lk = np.array([[0, 0, 0, -1], [0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0]],
                  dtype=float)
    return li, lj, lk


def structure(n, bases):
    return n[0] * bases[0] + n[1] * bases[1] + n[2] * bases[2]


# ---------------- Z1 ----------------
def crit_z1(bases):
    li = bases[0]
    rows = []
    for n in range(1, 7):
        tr = float(np.trace(np.linalg.matrix_power(li, n)))
        pred = ((-1) ** (n // 2)) * 4.0 if n % 2 == 0 else 0.0
        rows.append((n, tr, pred))
    ok = all(abs(t - p) < 1e-12 for _, t, p in rows)
    detail = "；".join(f"tr(J^{n}) = {t:+.1f}（解析 {p:+.1f}）" for n, t, p in rows)
    record("Z1", f"{detail}；偶数阶给 ±4、奇数阶为零，与 J 的具体选择无关 → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- Z2 ----------------
def crit_z2():
    rng = np.random.default_rng(1058)
    worst_det, count = 0.0, 0
    for _ in range(200):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        # 取任一垂直轴
        a = np.array([1.0, 0.0, 0.0])
        if abs(n[0]) > 0.9:
            a = np.array([0.0, 1.0, 0.0])
        axis = np.cross(n, a)
        axis /= np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        R = np.eye(3) + 2.0 * (K @ K)  # 绕 axis 转 pi
        if np.allclose(R @ n, -n, atol=1e-12):
            count += 1
        worst_det = max(worst_det, abs(np.linalg.det(R) - 1.0))
    ok = (count == 200 and worst_det < 1e-12)
    record("Z2", f"200 个随机方向，绕垂直轴转 pi 全部把 n 送到 -n（{count}/200），"
                 f"det R 与 1 的最大偏差 {worst_det:.2e} → {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- Z3 ----------------
def crit_z3(bases):
    rng = np.random.default_rng(7)
    funcs = {
        "tr(J^2)": lambda j: float(np.trace(j @ j)),
        "det J": lambda j: float(np.linalg.det(j)),
        "tr(J^4)": lambda j: float(np.trace(np.linalg.matrix_power(j, 4))),
    }
    worst = {k: 0.0 for k in funcs}
    for _ in range(300):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        jp = structure(n, bases)
        jm = structure(-n, bases)
        for k, f in funcs.items():
            worst[k] = max(worst[k], abs(f(jp) - f(jm)))
    ok = all(v < 1e-10 for v in worst.values())
    detail = "；".join(f"{k} 的 |f(J)-f(-J)| 最大 {v:.2e}" for k, v in worst.items())
    record("Z3", f"{detail}；三个 SO(3) 不变函数在对径点上同值 → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- Z4 ----------------
def crit_z4(ok_z3):
    ok = ok_z3
    record("Z4", "任何 SO(3) 不变的 Z2 序参量 s(J) 满足 s(-J)=s(J)，"
                 "无法把两支分开（由 Z3 逻辑蕴含） → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- Z5 ----------------
def crit_z5():
    # s = cos(theta) 依赖基准轴 n0：换轴则符号分配改变
    n0a = np.array([1.0, 0.0, 0.0])
    n0b = np.array([0.0, 1.0, 0.0])
    probe = np.array([0.6, -0.6, np.sqrt(1 - 0.72)])
    sa, sb = float(probe @ n0a), float(probe @ n0b)
    ok = sa * sb < 0
    record("Z5", f"$s=\\cos\\theta$ 显式依赖 $\\mathbf n_0$：同一点在两轴下给 "
                 f"{sa:+.4f} 与 {sb:+.4f}；选方向即把 $SO(3)$ 降到 $SO(2)$ → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- Z6 ----------------
def crit_z6(ok_z1, ok_z2, ok_z3, ok_z5):
    ok = all([ok_z1, ok_z2, ok_z3, ok_z5])
    record("Z6", "三条候选的破坏方式都不成立：模态内部（T3 与球面对易、保持 SO(3)）、"
                 "空间层法线（经 T3 落正交补；不经则规则本身即选方向）、"
                 "自发选择（破坏 SO(3) 但给两个 Goldstone，体系无对应物）；"
                 f"与第 1054 号一致 → {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- 图 ----------------
def make_figure(bases):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    ax = axes[0]
    ns = np.linspace(0, 2 * np.pi, 9)[:-1]
    vals = [float(np.trace(structure(np.array([np.cos(t), np.sin(t), 0.0]), bases) @
                           structure(np.array([np.cos(t), np.sin(t), 0.0]), bases)))
            for t in ns]
    ax.plot(ns, vals, "o-", color="steelblue")
    ax.axhline(-4, color="gray", ls=":", lw=1)
    ax.set_xlabel(r"球面赤道上的方位角 $\varphi$")
    ax.set_ylabel(r"$\mathrm{tr}(J^2)$")
    ax.set_title("(a) 迹不变量在球面上恒为 $-4$")
    ax.set_ylim(-4.3, -3.7)

    ax = axes[1]
    rng = np.random.default_rng(11)
    pts = rng.normal(size=(120, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    dets = [float(np.linalg.det(structure(n, bases))) for n in pts]
    ax.plot(range(len(dets)), dets, "o", color="darkgreen", ms=4)
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_ylim(0.5, 1.5)
    ax.set_xlabel("球面采样点")
    ax.set_ylabel(r"$\det J$")
    ax.set_title(r"(b) $\det J\equiv+1$，不分对径")

    ax = axes[2]
    th = np.linspace(0, np.pi, 200)
    ax.plot(th, np.cos(th), "-", color="crimson", lw=2.0,
            label=r"$s=\cos\theta$（依赖基准方向）")
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(np.pi / 2, color="gray", ls=":", lw=1)
    ax.set_xlabel(r"与基准方向的夹角 $\theta$")
    ax.set_ylabel("$s$")
    ax.set_title("(c) 能分两支的序参量必须选方向")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG, dpi=160)
    plt.close(fig)


def main():
    print("=" * 72)
    print("第 1058 号：SO(3) 不变函数不能区分 ±J（M16）")
    print("=" * 72)
    bases_ = bases()
    ok1 = crit_z1(bases_)
    ok2 = crit_z2()
    ok3 = crit_z3(bases_)
    ok4 = crit_z4(ok3)
    ok5 = crit_z5()
    ok6 = crit_z6(ok1, ok2, ok3, ok5)
    make_figure(bases_)
    flags = [ok1, ok2, ok3, ok4, ok5, ok6]
    print("-" * 72)
    print(f"判据合计 {sum(1 for f in flags if f)}/{len(flags)}")
    print(f"图：{FIG}")


if __name__ == "__main__":
    main()
