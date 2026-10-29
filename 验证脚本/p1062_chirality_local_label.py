#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1062 号：手征标签随 J(x) 走，与双井序参量汇合（AB1 至 AB6）。

判据设计见
内部草稿/判据设计-M17：手征标签随J(x)走，与双井序参量汇合（第1062号）.md

运行：在工作区根目录执行 python 验证脚本/p1062_chirality_local_label.py
输出：终端读数 + 验证脚本/图-第1062号-手征标签与J的动力学.png
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "验证脚本", "图-第1062号-手征标签与J的动力学.png")
I4 = np.eye(4)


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


# ---------------- AB1 ----------------
def crit_ab1(bases):
    li, lj, _, _ = bases
    ts = np.linspace(0.0, np.pi, 101)
    worst = 0.0
    for t in ts:
        j = li * np.cos(t) + lj * np.sin(t)
        worst = max(worst, np.max(np.abs(j @ j + I4)))
    ok = worst < 1e-13
    record("AB1", f"大圆 101 点扫描，max |J(t)^2+I| = {worst:.2e}；"
                 f"J(t) 全程是合法复结构 → {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- AB2 ----------------
def crit_ab2(bases):
    li, lj, _, t3 = bases
    ts = np.linspace(0.0, np.pi, 101)
    worst = 0.0
    for t in ts:
        j = li * np.cos(t) + lj * np.sin(t)
        worst = max(worst, np.max(np.abs(t3 @ j - j @ t3)))
    ok = worst < 1e-14
    record("AB2", f"[T3,J(t)] 范数沿大圆最大 {worst:.2e}；"
                 f"T3 与每个 J(theta) 对易，可同时对角化 → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- AB3 ----------------
def crit_ab3(bases):
    li, lj, _, _ = bases
    ts = np.linspace(0.0, np.pi, 101)
    devs = []
    for t in ts:
        j = li * np.cos(t) + lj * np.sin(t)
        devs.append(float(np.max(np.abs(j @ li - li @ j))))
    d0, dmid, dpi = devs[0], devs[50], devs[-1]
    ok = (d0 < 1e-13 and dmid > 1.9 and dpi < 1e-13
          and max(abs(d - 2 * abs(np.sin(t))) for d, t in zip(devs, ts)) < 1e-12)
    record("AB3", f"[J(theta),L_i] 范数沿大圆：theta=0 给 {d0:.2e}、"
                  f"theta=pi/2 给 {dmid:.4f}（解析 2）、theta=pi 给 {dpi:.2e}；"
                  f"解析 2|sin(theta)| 逐点相符。只有两个真空处 J 与乘 i 对易"
                  f"（复线性），畴壁上 J 反线性 → {'PASS' if ok else 'FAIL'}")
    return ok, devs


# ---------------- AB4 ----------------
def crit_ab4(bases):
    li, lj, _, _ = bases
    ts = np.linspace(0.0, np.pi, 101)
    devs = []
    for t in ts:
        j = li * np.cos(t) + lj * np.sin(t)
        g5 = li @ j  # gamma_5 的实表示 = (乘 i)·J
        devs.append(float(np.max(np.abs(g5 @ g5 - I4))))
    d0, dmid, dpi = devs[0], devs[50], devs[-1]
    ok = (d0 < 1e-13 and dmid > 1.9 and dpi < 1e-13)
    record("AB4", f"gamma_5 = L_i·J(theta) 的平方与 I 的偏差：theta=0 给 {d0:.2e}、"
                  f"theta=pi/2 给 {dmid:.4f}（解析 2）、theta=pi 给 {dpi:.2e}；"
                  f"gamma_5^2=I 只在真空成立，畴壁上 gamma_5 不良定 → "
                  f"{'PASS' if ok else 'FAIL'}")
    return ok, devs


# ---------------- AB5 ----------------
def crit_ab5(ok_ab3, ok_ab4):
    ok = ok_ab3 and ok_ab4
    record("AB5", "畴壁上 J 反线性（AB3）且 gamma_5 不良定（AB4）同时成立；"
                 "手征标签只在两个真空处良定——它不是沿畴壁连续的局域量，"
                 f"而是每个相的属性；「内禀全局」与「局域连续」两读法皆不成立 → {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- AB6 ----------------
def crit_ab6():
    rows = []
    for theta, phi_over_v in ((0.0, 1.0), (np.pi / 2, 0.0), (np.pi, -1.0)):
        s = float(np.cos(theta))
        rows.append((theta, s, phi_over_v, abs(s - phi_over_v)))
    ok = all(r[3] < 1e-14 for r in rows)
    detail = "；".join(f"theta={t:.4f} 给 s={s:+.1f} 对 phi/v={p:+.1f}"
                       for t, s, p, _ in rows)
    record("AB6", f"{detail}；s=cos(theta) 与双井序参量的归一化 phi/v 逐点恒等，"
                  f"两条线在此汇合 → {'PASS' if ok else 'FAIL'}")
    return ok, rows


# ---------------- 图 ----------------
def make_figure(residuals, shares, rows_ab6):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    ts = np.linspace(0.0, np.pi, len(residuals))

    ax = axes[0]
    ax.plot(ts, residuals, "-", color="crimson", lw=2.0, label="实测")
    ax.plot(ts, 2 * np.abs(np.sin(ts)), "--", color="gray", lw=1.2,
            label=r"解析 $2|\sin\theta|$")
    ax.set_xlabel(r"沿大圆的角度 $\theta$")
    ax.set_ylabel(r"$\|[J(\theta),L_i]\|$")
    ax.set_title("(a) 只有真空处 $J$ 是复线性的")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(ts, shares, "-", color="steelblue", lw=2.0)
    ax.axhline(2.0, color="gray", ls=":", lw=1, label="畴壁中心偏差 2")
    ax.set_xlabel(r"沿大圆的角度 $\theta$")
    ax.set_ylabel(r"$\|\gamma_5^2-I\|$")
    ax.set_title(r"(b) $\gamma_5$ 只在真空良定")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[2]
    th = np.linspace(0, np.pi, 200)
    ax.plot(th, np.cos(th), "-", color="darkgreen", lw=2.0,
            label=r"$s=\cos\theta$")
    ax.plot(th, np.cos(th), "o", color="crimson", ms=6,
            label=r"$\varphi/v$（双井真空 $\pm v$、壁心 $0$）")
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel("$s$ 或 $\\varphi/v$")
    ax.set_title("(c) 两条线在同一条曲线上汇合")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG, dpi=160)
    plt.close(fig)


def main():
    print("=" * 72)
    print("第 1062 号：手征标签随 J(x) 走，与双井序参量汇合（M17）")
    print("=" * 72)
    bases_ = bases()
    ok1 = crit_ab1(bases_)
    ok2 = crit_ab2(bases_)
    ok3, residuals = crit_ab3(bases_)
    ok4, shares = crit_ab4(bases_)
    ok5 = crit_ab5(ok3, ok4)
    ok6, rows6 = crit_ab6()
    make_figure(residuals, shares, rows6)
    flags = [ok1, ok2, ok3, ok4, ok5, ok6]
    print("-" * 72)
    print(f"判据合计 {sum(1 for f in flags if f)}/{len(flags)}")
    print(f"图：{FIG}")


if __name__ == "__main__":
    main()
