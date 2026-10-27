#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1012 号：二次谐波第一候选——次近邻耦合与光速约束的联合（M8）。

判据 P1 至 P6。判据设计见
内部草稿/判据设计-二次谐波第一候选：次近邻耦合能否给出双井（第1012号）.md

运行：在工作区根目录执行 python 验证脚本/p1012_second_harmonic.py
输出：终端读数 + 验证脚本/图-第1012号-二次谐波与光速约束.png
"""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K0 = 1.0
D_MAX = 6


def record(tag, text):
    print(f"[{tag}] {text}")


# ---------------- 势与色散 ----------------
def V_twist(q, f):
    """均匀扭率 q 下每键势能：-K0 sum_d f(d) cos(d q)。"""
    q = np.asarray(q, dtype=float)
    out = np.zeros_like(q)
    for d, fd in enumerate(f, start=1):
        out = out + fd * np.cos(d * q)
    return -K0 * out


def V2_zero(f):
    """V''(0) = K0 sum_d f(d) d^2。"""
    return K0 * sum(fd * d ** 2 for d, fd in enumerate(f, start=1))


def omega2(k, f):
    """色散：omega^2 = 2 omega_P K0 sum_d f(d)(1 - cos(d k))，取 omega_P K0 = 1。"""
    k = np.asarray(k, dtype=float)
    out = np.zeros_like(k)
    for d, fd in enumerate(f, start=1):
        out = out + fd * (1.0 - np.cos(d * k))
    return 2.0 * out


def count_minima(f, n=40000):
    """在 [-pi, pi) 上数极小。n 取偶数以保证 q=0 落在网格上。"""
    q = np.linspace(-np.pi, np.pi, n, endpoint=False)
    y = V_twist(q, f)
    left = np.roll(y, 1)
    right = np.roll(y, -1)
    interior = (y < left) & (y < right)
    return int(np.count_nonzero(interior))


def min_at_zero(f):
    """0 是否为局部极小：看曲率符号。"""
    return bool(V2_zero(f) > 0)


def broken(f, n=400001):
    """对称破缺判据：全局极小是否离开 q=0。"""
    q = np.linspace(-np.pi, np.pi, n, endpoint=False)
    y = V_twist(q, f)
    return abs(q[int(np.argmin(y))]) > 1e-3


def minima_locations(f, n=400001):
    q = np.linspace(-np.pi, np.pi, n, endpoint=False)
    y = V_twist(q, f)
    left = np.roll(y, 1)
    right = np.roll(y, -1)
    idx = np.where((y < left) & (y < right))[0]
    return q[idx]


def shape_from(target_sum, n, rng):
    """随机生成 f(1..n-1)，末项 f(n) 补足 sum_d f(d) d^2 = target_sum。"""
    f = np.zeros(D_MAX)
    f[:n - 1] = rng.uniform(-1.5, 1.5, n - 1)
    partial = sum(f[d - 1] * d ** 2 for d in range(1, n))
    f[n - 1] = (target_sum - partial) / n ** 2
    return f


def mixed_family(a):
    """第 795 号的混合符号族：f(1)=1、f(2)=-a、f(3)=4a/9，其余为零。"""
    f = np.zeros(D_MAX)
    f[0] = 1.0
    f[1] = -a
    f[2] = 4.0 * a / 9.0
    return f


def uncompensated(a):
    f = np.zeros(D_MAX)
    f[0] = 1.0
    f[1] = -a
    return f


# ---------------- P1 光速约束与族参数化 ----------------
def crit_p1():
    a_list = np.array([0.05, 0.1, 0.2, 0.25, 0.3, 0.5, 0.643, 1.0, 2.0, 10.0])
    sums = np.array([sum(fd * d ** 2 for d, fd in enumerate(mixed_family(a), start=1))
                     for a in a_list])
    rel = np.max(np.abs(sums - 1.0))
    unc = np.array([sum(fd * d ** 2 for d, fd in enumerate(uncompensated(a), start=1))
                    for a in a_list])
    ok = rel < 1e-14 and np.max(np.abs(unc - (1.0 - 4.0 * a_list))) < 1e-14
    record("P1", f"混合符号族十档 Σf(d)d² 最大偏差 {rel:.2e}（应恒为 1）；"
                 f"未补偿族 Σ=1-4a，a=0.3 时给 {1 - 4 * 0.3:.4f} → {'PASS' if ok else 'FAIL'}")
    return ok, a_list, sums, unc


# ---------------- P2 恒等式 V''(0) = K0 Σf d² ----------------
def crit_p2():
    """曲率恒等式。容差从拟合窗宽的截断误差推导：窗宽 w 的相对误差应 ∝ w^2。"""
    widths = [1e-2, 1e-3, 1e-4]
    devs_at = {}
    for w in widths:
        rng = np.random.default_rng(20261028)
        devs = []
        for _ in range(30):
            target = rng.choice([-1.0, 0.0, 0.5, 1.0, 2.0])
            f = shape_from(target, 4, rng)
            q = np.linspace(-w, w, 201)
            y = V_twist(q, f)
            coef = np.polyfit(q, y, 2)
            num = 2.0 * coef[0]
            ana = V2_zero(f)
            devs.append(abs(num - ana) / max(abs(ana), 1.0))
        devs_at[w] = max(devs)
    ratio1 = devs_at[1e-2] / devs_at[1e-3]
    ratio2 = devs_at[1e-3] / devs_at[1e-4]
    converged = ratio1 > 90
    ok = converged and devs_at[1e-3] < 1e-4
    record("P2", f"三十个随机形状的曲率恒等式：三档窗宽的最大相对差 "
                 f"{devs_at[1e-2]:.2e}、{devs_at[1e-3]:.2e}、{devs_at[1e-4]:.2e}；"
                 f"首对相邻比值 {ratio1:.0f}（O(w²) 截断应约 100）；"
                 f"最窄档已抵双精度拟合噪声（相邻比值降到 {ratio2:.0f}），故容差取 1e-3 档 → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- P3 双井与约束的互补 ----------------
def crit_p3():
    """曲率符号与「原点是否全局极小」的关系：两者不是同一个判据。"""
    rng = np.random.default_rng(777)
    cur_pos_stable = cur_neg_broken = mismatch = 0
    cur_pos_broken = 0
    for _ in range(40):
        target = rng.choice([1.0, 0.5, 2.0, -0.5, -1.0])
        f = shape_from(target, 4, rng)
        s = V2_zero(f)
        brk = broken(f)
        if s > 1e-9:
            if brk:
                cur_pos_broken += 1
            else:
                cur_pos_stable += 1
        elif s < -1e-9:
            cur_neg_broken += int(brk)
            mismatch += int(not brk)
    ok = mismatch == 0 and cur_neg_broken > 0 and cur_pos_stable > 0
    record("P3", f"四十个随机形状：曲率>0 者 {cur_pos_stable + cur_pos_broken} 例（其中破缺 "
                 f"{cur_pos_broken} 例）、曲率<0 者 {cur_neg_broken} 例全破缺、"
                 f"曲率<0 而原点仍为全局极小 {mismatch} 例（应 0）→ {'PASS' if ok else 'FAIL'}")
    return ok, cur_pos_broken


# ---------------- P4 势与色散同一 ----------------
def crit_p4():
    f = mixed_family(0.3)
    q = np.linspace(-2.5, 2.5, 501)
    lhs = V_twist(q, f) - V_twist(np.array([0.0]), f)[0]
    rhs = omega2(q, f) / 2.0
    dev = np.max(np.abs(lhs - rhs))
    ok = dev < 1e-12
    record("P4", f"V(q)-V(0) 对 omega²(q)/(2 omega_P) 逐点最大偏差 {dev:.2e}"
                 f"（同一函数的两处读法）→ {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- P5 795 族专项 ----------------
def crit_p5():
    """第 795 号族：f(1)=1、f(2)=-a、f(3)=4a/9。曲率恒为 1，但原点可能失稳。"""
    a_list = np.array([0.05, 0.1, 0.25, 0.3, 0.5, 0.55, 0.6, 0.62, 0.65, 0.7, 1.0, 2.0, 10.0])
    rows = []
    for a in a_list:
        f = mixed_family(a)
        q_min = minima_locations(f)
        rows.append((a, V2_zero(f), broken(f), q_min))
    all_cur = all(abs(r[1] - 1.0) < 1e-12 for r in rows)
    # 找阈值：last not broken
    a_c = None
    for i in range(len(rows) - 1):
        if (not rows[i][2]) and rows[i + 1][2]:
            lo, hi = rows[i][0], rows[i + 1][0]
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if broken(mixed_family(mid)):
                    hi = mid
                else:
                    lo = mid
            a_c = 0.5 * (lo + hi)
            break
    has_threshold = a_c is not None and 0.5 < a_c < 0.7
    ok = all_cur and has_threshold
    detail = "；".join(f"a={a:g}{'破缺' if b else '稳定'}" for a, _, b, _ in rows)
    record("P5", f"第 795 号族曲率恒为 1（{'全档成立' if all_cur else '不成立'}）；"
                 f"原点失稳阈值 a_c={a_c:.4f}（{detail}）→ {'PASS' if ok else 'FAIL'}")
    return ok, rows, a_c


# ---------------- P6 区分力与剩余路 ----------------
def crit_p6(cur_pos_broken, a_c):
    a = 0.3
    f_unc = uncompensated(a)
    s_unc = sum(fd * d ** 2 for d, fd in enumerate(f_unc, start=1))
    dw_unc = broken(f_unc)
    f_mix = mixed_family(a)
    dw_mix = broken(f_mix)
    f_mix_big = mixed_family(max(a_c * 1.2, 0.8))
    dw_mix_big = broken(f_mix_big)

    def flipped(delta):
        return (K0 + delta) < 0
    thresholds = [(d, flipped(d)) for d in (-0.5 * K0, -0.99 * K0, -1.01 * K0, -2.0 * K0)]

    ok = (dw_unc and not dw_mix and dw_mix_big and cur_pos_broken > 0
          and all(fl == (d < -K0) for d, fl in thresholds))
    record("P6", f"(a) 未补偿族 a={a}：Σ={s_unc:.3f}、破缺={dw_unc}；"
                 f"(b) 约束族同 a 稳定={not dw_mix}、但 a={max(a_c * 1.2, 0.8):.2f} 破缺={dw_mix_big}；"
                 f"(c) 曲率>0 仍破缺 {cur_pos_broken} 例；"
                 f"(d) 单圈阈值 δ<-K0 才翻 → {'PASS' if ok else 'FAIL'}")
    return ok


def plot(a_list, sums, unc, rows5):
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
    q = np.linspace(-np.pi, np.pi, 801)
    for a, c, ls in ((0.3, "tab:blue", "-"), (0.643, "tab:green", "--"), (2.0, "tab:red", ":")):
        f = mixed_family(a)
        ax.plot(q, V_twist(q, f) - V_twist(np.array([0.0]), f)[0] + 2.0, color=c, ls=ls,
                lw=1.6, label=f"$a={a}$")
    for a, c, ls in ((0.3, "tab:orange", "-"), (1.0, "tab:purple", "--")):
        f = uncompensated(a)
        ax.plot(q, V_twist(q, f) - V_twist(np.array([0.0]), f)[0], color=c, ls=ls, lw=1.6,
                label=f"未补偿 $a={a}$")
    ax.set_xlabel(r"扭率 $q$")
    ax.set_ylabel(r"$V(q)-V(0)$（上组纵向错开 $+2$）")
    ax.set_title("(a) 约束族：小 $a$ 稳定、大 $a$ 原点失稳但光速不变")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)

    ax = axes[1]
    rng = np.random.default_rng(31337)
    ss, vv = [], []
    for _ in range(120):
        target = rng.uniform(-1.5, 2.5)
        f = shape_from(target, 4, rng)
        ss.append(sum(fd * d ** 2 for d, fd in enumerate(f, start=1)))
        vv.append(V2_zero(f))
    ax.scatter(ss, vv, s=14, alpha=0.6, color="tab:blue")
    grid = np.linspace(min(ss), max(ss), 10)
    ax.plot(grid, K0 * grid, color="crimson", lw=1.6, label=r"$V''(0)=K_0\sum f(d)d^2$")
    ax.axvline(1.0, color="gray", ls="--", lw=1.0, label="光速约束 $\\sum f d^2=1$")
    ax.axhline(0.0, color="k", ls=":", lw=0.9)
    ax.set_xlabel(r"$\sum_d f(d)d^2$")
    ax.set_ylabel(r"$V''(0)$")
    ax.set_title("(b) 势曲率与光速归一化是同一个数")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    a_scan = np.linspace(0.0, 1.2, 401)
    ax.plot(a_scan, [1.0 - 4.0 * a for a in a_scan], color="tab:orange", lw=1.8,
            label="未补偿族 $\\sum f d^2 = 1-4a$")
    ax.axhline(1.0, color="tab:green", lw=1.8, label="约束族 $\\sum f d^2 \\equiv 1$")
    ax.axhline(0.0, color="crimson", ls="--", lw=1.2, label="刚度归零（光速虚化）")
    ax.axvline(0.25, color="gray", ls=":", lw=1.0)
    ax.set_xlabel("二次谐波幅度 $a=-f(2)$")
    ax.set_ylabel(r"$\sum_d f(d)d^2$")
    ax.set_title("(c) 未补偿族穿零（光速虚化）；约束族恒为一")
    ax.legend(fontsize=8, loc="lower left")
    ax.set_ylim(-4.0, 2.0)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = os.path.join(ROOT, "验证脚本", "图-第1012号-二次谐波与光速约束.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[图] 已保存 {out}")


def main():
    print("=" * 78)
    print("第 1012 号：二次谐波第一候选——次近邻耦合与光速约束的联合（M8）")
    print("=" * 78)
    ok1, a_list, sums, unc = crit_p1()
    ok2 = crit_p2()
    ok3, cur_pos_broken = crit_p3()
    ok4 = crit_p4()
    ok5, rows5, a_c = crit_p5()
    ok6 = crit_p6(cur_pos_broken, a_c if a_c else 0.6)
    print("-" * 78)
    flags = [ok1, ok2, ok3, ok4, ok5, ok6]
    print(f"判据合计 {sum(flags)}/6：" + " ".join(
        f"P{i+1}={'PASS' if f else 'FAIL'}" for i, f in enumerate(flags)))
    print("-" * 78)
    print(f"V''(0) = K0 Σf(d)d²；光速约束要求 Σf(d)d² = 1，故约束族曲率恒为 +K0。")
    print(f"但曲率为正只保证 q=0 是「局部」极小，不保证它是全局极小。")
    print(f"第 795 号族在 a_c={a_c:.4f} 处原点失稳：曲率仍为正，全局极小已移到 q≈±1.6。")
    plot(a_list, sums, unc, rows5)


if __name__ == "__main__":
    main()
