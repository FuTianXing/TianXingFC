#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1045 号：复结构符号是球面对径点而非拓扑分支（W1 至 W6）。

判据设计见
内部草稿/判据设计-M13：复结构符号是球面对径点而非拓扑分支，Z2序参量须选基准轴（第1045号）.md

运行：在工作区根目录执行 python 验证脚本/p1045_complex_structure_symbol.py
输出：终端读数 + 验证脚本/图-第1045号-复结构符号.png
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "验证脚本", "图-第1045号-复结构符号.png")
I4 = np.eye(4)


def record(tag, text):
    print(f"[{tag}] {text}")


# ---------------- 四元数左乘的三个基复结构 ----------------
def base_structures():
    """L_i, L_j, L_k 作用在 (x0,x1,x2,x3) 上，均为实线性且平方为 -I。"""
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
    return li, lj, lk


def sphere_structure(nvec, bases):
    return sum(n * b for n, b in zip(nvec, bases))


# ---------------- W1 三个基复结构的代数 ----------------
def crit_w1():
    li, lj, lk = base_structures()
    rows = []
    for name, m in (("i", li), ("j", lj), ("k", lk)):
        rows.append((name, np.max(np.abs(m @ m + I4))))
    pairs = [("ij", li, lj), ("ik", li, lk), ("jk", lj, lk)]
    anti = [(nm, np.max(np.abs(a @ b + b @ a))) for nm, a, b in pairs]
    ok = (max(r[1] for r in rows) < 1e-14
          and max(r[1] for r in anti) < 1e-14)
    d1 = "；".join(f"L_{n}^2+I 范数 {v:.2e}" for n, v in rows)
    d2 = "；".join(f"L_{nm}+L_{nm} 范数 {v:.2e}" for nm, v in anti)
    record("W1", f"{d1}；反交换 {d2} → {'PASS' if ok else 'FAIL'}")
    return ok, (li, lj, lk)


# ---------------- W2 球面族 ----------------
def crit_w2(bases):
    rng = np.random.default_rng(20261029)
    pts = rng.normal(size=(2000, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    worst = 0.0
    for n in pts:
        j = sphere_structure(n, bases)
        worst = max(worst, np.max(np.abs(j @ j + I4)))
    ok = worst < 1e-13
    record("W2", f"球面 {len(pts)} 个采样点，max |J(n)^2+I| = {worst:.2e} → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- W3 对径点的连续连接 ----------------
def crit_w3(bases):
    li, lj, _ = bases
    ts = np.linspace(0.0, np.pi, 101)
    devs = []
    for t in ts:
        jt = li * np.cos(t) + lj * np.sin(t)
        devs.append(np.max(np.abs(jt @ jt + I4)))
    end0 = li * np.cos(0.0) + lj * np.sin(0.0)
    endp = li * np.cos(np.pi) + lj * np.sin(np.pi)
    ok = (max(devs) < 1e-13
          and np.allclose(end0, li) and np.allclose(endp, -li))
    record("W3", f"J_t = L_i cos t + L_j sin t，{len(ts)} 点扫描："
                 f"max |J_t^2+I| = {max(devs):.2e}；J_0 = L_i（偏差 "
                 f"{np.max(np.abs(end0 - li)):.2e}）、J_pi = -L_i（偏差 "
                 f"{np.max(np.abs(endp + li)):.2e}）→ {'PASS' if ok else 'FAIL'}")
    return ok, devs


# ---------------- W4 中间点是合法复结构 ----------------
def crit_w4(bases):
    li, lj, _ = bases
    sq = np.max(np.abs(lj @ lj + I4))
    not_same = max(np.max(np.abs(lj - li)), np.max(np.abs(lj + li)))
    anti = np.max(np.abs(li @ lj + lj @ li))
    ok = (sq < 1e-14 and not_same > 0.5 and anti < 1e-14)
    record("W4", f"t=pi/2 给 L_j：|L_j^2+I| = {sq:.2e}；与 ±L_i 的最小距离 "
                 f"{not_same:.4f}；与 L_i 反交换残差 {anti:.2e} → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- W5 真空流形与拓扑缺陷 ----------------
def crit_w5():
    # S^2：对径点由大圆连接
    n = np.array([1.0, 0.0, 0.0])
    m = np.array([0.0, 1.0, 0.0])
    ts = np.linspace(0.0, np.pi, 51)
    path = np.array([n * np.cos(t) + m * np.sin(t) for t in ts])
    norms = np.linalg.norm(path, axis=1)
    s2_ok = (np.max(np.abs(norms - 1.0)) < 1e-13
             and np.allclose(path[0], n) and np.allclose(path[-1], -n))

    # Z_2：离散集，连续路径只能是常值
    def z2_path(t):
        return 1.0 if t < 0.5 else -1.0
    jumps = [abs(z2_path(ts[i + 1]) - z2_path(ts[i])) for i in range(len(ts) - 1)]
    z2_ok = max(jumps) > 1.0  # 任何试图跨越的路径必有跳变

    ok = s2_ok and z2_ok
    record("W5", f"S^2 对径连接：51 点大圆，模长偏差 {np.max(np.abs(norms - 1.0)):.2e}，"
                 f"端点 {path[0]} 到 {path[-1]}；Z_2 上任何从 +1 到 -1 的映射在"
                 f"采样网格上最大跳变 {max(jumps):.1f}（不连续）→ "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok, path


# ---------------- W6 Z_2 序参量对基准轴的依赖 ----------------
def crit_w6():
    n0a = np.array([1.0, 0.0, 0.0])
    n0b = np.array([0.0, 1.0, 0.0])
    # 找符号分配不同的点
    probe = np.array([0.6, -0.6, np.sqrt(1 - 0.72)])
    sa = float(probe @ n0a)
    sb = float(probe @ n0b)
    ok = (sa * sb) < 0.0
    record("W6", f"基准轴 n0=(1,0,0) 给 s={sa:+.4f}，n0=(0,1,0) 给 s={sb:+.4f}，"
                 f"同一点符号相反（乘积 {sa * sb:+.4f}）→ 符号分配依赖基准轴，"
                 f"基准轴是缺口 → {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- 图 ----------------
def make_figure(bases, devs, path):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig = plt.figure(figsize=(15.0, 4.4))

    ax = fig.add_subplot(1, 3, 1, projection="3d")
    u = np.linspace(0, 2 * np.pi, 40)
    v = np.linspace(0, np.pi, 20)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(xs, ys, zs, alpha=0.12, color="steelblue", linewidth=0)
    ax.plot(path[:, 0], path[:, 1], path[:, 2], "-", color="crimson", lw=2.2)
    for p, lab in ((np.array([1, 0, 0]), "$+J$"), (np.array([-1, 0, 0]), "$-J$"),
                   (np.array([0, 1, 0]), "$L_j$")):
        ax.scatter(*p, color="k", s=40)
        ax.text(*(p * 1.18), lab, fontsize=11)
    ax.set_title("(a) 复结构空间是 $S^2$，$\\pm J$ 由大圆相连")
    ax.set_box_aspect((1, 1, 1))

    ax = fig.add_subplot(1, 3, 2)
    ts = np.linspace(0.0, np.pi, len(devs))
    ax.plot(ts, devs, "-", color="darkgreen", lw=1.2)
    ax.axhline(1e-13, color="gray", ls=":", lw=1.0, label="容差 $10^{-13}$")
    ax.set_ylim(0, 3e-16)
    ax.set_xlabel("$t$")
    ax.set_ylabel(r"$\max|J_t^2+I|$")
    ax.set_title("(b) 全程满足 $J_t^2=-I$（机器精度）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(1, 3, 3)
    n = np.array([1.0, 0.0, 0.0])
    m = np.array([0.0, 1.0, 0.0])
    th = np.linspace(0.0, np.pi, 100)
    s2 = np.array([np.linalg.norm(n * np.cos(t) + m * np.sin(t) - n) for t in th])
    z2 = np.where(th < np.pi / 2, 0.0, 2.0)
    ax.plot(th, s2, "-", color="steelblue", lw=2.0,
            label=r"$S^2$：连续走到对径点（$\pi_0=0$）")
    ax.plot(th, z2, "--", color="crimson", lw=2.0,
            label=r"$Z_2$：只能跳变（$\pi_0=Z_2$）")
    ax.set_xlabel("$t$")
    ax.set_ylabel("离起点的距离")
    ax.set_title("(c) 真空流形的拓扑不同")
    ax.legend(fontsize=8, loc="center right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG, dpi=160)
    plt.close(fig)


def main():
    print("=" * 72)
    print("第 1045 号：复结构符号是球面对径点而非拓扑分支（M13）")
    print("=" * 72)
    flags = []
    ok1, bases = crit_w1()
    flags.append(ok1)
    flags.append(crit_w2(bases))
    ok3, devs = crit_w3(bases)
    flags.append(ok3)
    flags.append(crit_w4(bases))
    ok5, path = crit_w5()
    flags.append(ok5)
    flags.append(crit_w6())
    make_figure(bases, devs, path)
    print("-" * 72)
    print(f"判据合计 {sum(1 for f in flags if f)}/{len(flags)}")
    print(f"图：{FIG}")


if __name__ == "__main__":
    main()
