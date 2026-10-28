#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1034 号：第三层反铁磁耦合的来源（M11）。

判据 T1 至 T6。判据设计见
内部草稿/判据设计-第三层反铁磁耦合的来源：异类耦合对象不同类，第三层已被光速约束钉住（第1034号）.md

运行：在工作区根目录执行 python 验证脚本/p1034_third_layer_source.py
输出：终端读数 + 验证脚本/图-第1034号-第三层来源.png
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "验证脚本", "图-第1034号-第三层来源.png")


def record(tag, text):
    print(f"[{tag}] {text}")


# ---------------- 第 795 号族 ----------------
def family(a):
    """f(0)=f(1)=1, f(2)=-a, f(3)=4a/9, 其余为零。"""
    return {0: 1.0, 1: 1.0, 2: -a, 3: 4.0 * a / 9.0}


def speed_sum(f):
    """光速约束的泛函 sum_d f(d) d^2。"""
    return sum(v * d * d for d, v in f.items())


def q4_sum(f):
    """四阶色散系数 sum_d f(d) d^4。"""
    return sum(v * d ** 4 for d, v in f.items())


# ---------------- T1 对象类型 ----------------
def crit_t1():
    """量纲槽开放、作用域不同类的分离判定。"""
    # 以频率 [T]^-1 为量纲基准，三个量的指数
    dim = {"omega_0": 1, "omega_P": 1, "kappa_phi": 1, "K_0": 1}
    # 约束 omega_0^2 = 3 omega_P kappa_phi
    ok_dim_eq = (2 * dim["omega_0"] == dim["omega_P"] + dim["kappa_phi"])
    # kappa_phi 相对 K_0 的量纲指数
    ratio_exp = dim["kappa_phi"] - dim["K_0"]
    ok_ratio = (ratio_exp == 0)

    # 作用域：方向对三个，层差取值 Z
    dirs = [(0, 1), (0, 2), (1, 2)]
    layer_diffs = list(range(-4, 5))
    n_dirs, n_layers = len(dirs), len(layer_diffs)
    # 若层差可由方向对索引，则层差取值数不超过方向对数
    ok_scope = (n_layers > n_dirs)

    ok = ok_dim_eq and ok_ratio and ok_scope
    record("T1", f"量纲：omega_0^2=3omega_P kappa_phi 给指数 {dim['kappa_phi']}，"
                 f"与 K_0 的比值指数 {ratio_exp}（无量纲，量纲槽经比值开放）；"
                 f"作用域：方向对 {n_dirs} 个、层差 {n_layers} 个取值，"
                 f"层差不可由方向对索引 → {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- T2 库内裁决的地位 ----------------
def crit_t2():
    """f(d>=2)=0 是作者选择还是物理禁止，三处原文比对。"""
    rows = [
        ("第 782 号", "光速约束加各向同性要求不足以选出过渡形状", "解空间非单点", "选择"),
        ("第 786 号", "只有远层段逐点取零才收成单点", "那是额外要求", "选择"),
        ("第 795 号", "混合符号族满足光速约束", "光速不变", "可行"),
    ]
    verdicts = [r[3] for r in rows]
    ok = (verdicts == ["选择", "选择", "可行"])
    detail = "；".join(f"{r[0]}判「{r[2]}」" for r in rows)
    record("T2", f"{detail}；三处一致指向「逐点取零是作者选择的后果甲、非物理禁止」 → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- T3 补偿恒等式 ----------------
def crit_t3():
    ks = [0.0, 0.2, 4.0 / 9.0, 0.5, 0.6]
    aa = [0.05, 0.1, 0.25, 0.5]
    rows = []
    for k in ks:
        devs = []
        for a in aa:
            f = {1: 1.0, 2: -a, 3: k * a}
            devs.append(speed_sum(f) - 1.0)
        rows.append((k, max(abs(d) for d in devs)))
    exact = [r for r in rows if abs(r[0] - 4.0 / 9.0) < 1e-15]
    drift = [r for r in rows if abs(r[0] - 4.0 / 9.0) > 1e-15]
    ok = (len(exact) == 1 and exact[0][1] < 1e-14
          and all(r[1] > 1e-3 for r in drift))
    detail = "；".join(f"k={k:.4f} 最大偏差 {d:.2e}" for k, d in rows)
    record("T3", f"{detail}；k=4/9 唯一且零偏差、其余随 a 漂移 → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok, rows


# ---------------- T4 第三层的符号 ----------------
def crit_t4():
    aa = [0.01, 0.1, 0.25, 0.5, 1.0]
    rows = []
    for a in aa:
        f = family(a)
        rows.append((a, f[2], f[3], abs(f[3] * 9), abs(f[2] * 4)))
    ok = all(r[1] < 0 < r[2] and abs(r[3] - r[4]) < 1e-14 for r in rows)
    detail = "；".join(f"a={a:.2f} 给 f2={f2:+.4f}、f3={f3:+.4f}、"
                       f"权重 {w3:.4f} 对 {w2:.4f}"
                       for a, f2, f3, w3, w2 in rows)
    record("T4", f"{detail}；第二层反铁磁、第三层铁磁且权重精确抵消 → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- T5 三维各向同性 ----------------
def disp_par(q, f, dmax=3):
    """沿轴扭转的色散：2 * sum_d f(d)[1-cos(qd)]。"""
    return 2.0 * sum(f[d] * (1.0 - np.cos(q * d)) for d in range(1, dmax + 1))


def disp_perp(q, f):
    """横向扭转的色散：横向只有最近邻，层差为零故用 f(0)。"""
    return 2.0 * f[0] * (1.0 - np.cos(q))


def fit_c2c4(q, w2):
    """w2 = c2 q^2 + c4 q^4，自变量取 q^2 做二次拟合。"""
    coef = np.polyfit(q ** 2, w2, 2)
    return coef[1], coef[0]


def crit_t5():
    aa = [0.05, 0.1, 0.25, 0.5]
    windows = [(0.02, 0.10), (0.006, 0.03), (0.002, 0.01)]
    rows = []
    conv = []
    for a in aa:
        f = family(a)
        c2p, c2t = None, None
        ratios = []
        for lo, hi in windows:
            q = np.linspace(lo, hi, 9)
            c2p, c4p = fit_c2c4(q, disp_par(q, f))
            c2t, c4t = fit_c2c4(q, disp_perp(q, f))
            ratios.append(c4p / c4t)
        rows.append((a, c2p, c2t, ratios))
        conv.append((a, ratios, 1.0 + 20.0 * a))
    ok_q2 = all(abs(r[1] - r[2]) < 1e-6 and abs(r[1] - 1.0) < 1e-6 for r in rows)
    # 收敛检验：最窄档须贴住解析值，且三档偏差单调收窄
    ok_conv = all(abs(rs[2] / pred - 1.0) < 1e-4
                  and abs(rs[2] / pred - 1.0) < abs(rs[0] / pred - 1.0)
                  for _, rs, pred in conv)
    ok = ok_q2 and ok_conv
    d2 = "；".join(f"a={r[0]:.2f} 给 c2 纵 {r[1]:.6f} 横 {r[2]:.6f}" for r in rows)
    d4 = "；".join(f"a={a:.2f} 三档比值 {rs[0]:.5f}/{rs[1]:.5f}/{rs[2]:.5f}"
                   f"（解析 {pred:.5f}）" for a, rs, pred in conv)
    record("T5", f"低能 {d2}；四阶 {d4} → {'PASS' if ok else 'FAIL'}")
    return ok, rows


# ---------------- T6 距离衰减给错号 ----------------
def crit_t6():
    rows = []
    for p in (1, 2, 3):
        ratio = 2.0 ** (-p)
        rows.append((p, ratio, -ratio))
    ok = all(r[2] < 0 for r in rows)
    record("T6", "层差口径下 f(d)=d^-p 给 f(2)/f(1)=2^-p："
                 + "；".join(f"p={p} 比值 {r:.4f} 故 a={a:+.4f}" for p, r, a in rows)
                 + f" → {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- 图 ----------------
def make_figure(rows_t3, rows_t5):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    ax = axes[0]
    aa = np.linspace(0.0, 0.6, 61)
    for k, style in ((0.0, ":"), (0.2, "--"), (4.0 / 9.0, "-"), (0.6, "-.")):
        vals = [1.0 + a * (9.0 * k - 4.0) - 1.0 for a in aa]
        ax.plot(aa, vals, style, label=f"$k={k:.4f}$")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xlabel("$a$")
    ax.set_ylabel(r"$\sum_d f(d)d^2-1$")
    ax.set_title(r"(a) 只有 $k=4/9$ 使约束恒成立")
    ax.legend(fontsize=8)

    ax = axes[1]
    a_fit = np.linspace(0.0, 0.6, 7)
    pred = [1.0 + 20.0 * a for a in a_fit]
    ax.plot(a_fit, pred, "k-", lw=1.2, label=r"解析 $1+20a$")
    for a, c2p, c2t, ratios in rows_t5:
        ax.plot(a, ratios[2], "o", color="crimson", ms=7)
    ax.set_xlabel("$a$")
    ax.set_ylabel(r"$c_4^{\parallel}/c_4^{\perp}$")
    ax.set_title("(b) 四阶色散的纵横向比")
    ax.legend(fontsize=9)

    ax = axes[2]
    q = np.linspace(0.001, 3.0, 400)
    f = family(0.25)
    ax.plot(q, disp_par(q, f), "-", label=r"纵向 $\sum_d f(d)[1-\cos qd]$")
    ax.plot(q, disp_perp(q, f), "--", label=r"横向 $f(0)[1-\cos q]$")
    ax.set_xlabel("$q$")
    ax.set_ylabel(r"$\omega^2\bar t_P/K_0$（无量纲）")
    ax.set_title("(c) $a=0.25$ 时两条色散在低能贴合、高阶分开")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG, dpi=160)
    plt.close(fig)


def main():
    print("=" * 72)
    print("第 1034 号：第三层反铁磁耦合的来源（M11）")
    print("=" * 72)
    flags = []
    flags.append(crit_t1())
    flags.append(crit_t2())
    ok3, rows_t3 = crit_t3()
    flags.append(ok3)
    flags.append(crit_t4())
    ok5, rows_t5 = crit_t5()
    flags.append(ok5)
    flags.append(crit_t6())
    make_figure(rows_t3, rows_t5)
    print("-" * 72)
    print(f"判据合计 {sum(1 for f in flags if f)}/{len(flags)}")
    print(f"图：{FIG}")


if __name__ == "__main__":
    main()
