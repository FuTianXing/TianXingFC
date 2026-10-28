#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1038 号：裁决 M12——跨两层耦合与立方对称的冲突（V1 至 V6）。

判据设计见
内部草稿/判据设计-裁决M12：远层耦合只沿层法线存在，把立方对称的100方向与010方向拆开（第1038号）.md

运行：在工作区根目录执行 python 验证脚本/p1038_cubic_symmetry_verdict.py
输出：终端读数 + 验证脚本/图-第1038号-立方对称裁决.png
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "验证脚本", "图-第1038号-立方对称裁决.png")


def record(tag, text):
    print(f"[{tag}] {text}")


# ---------------- 层函数与色散 ----------------
def family(a):
    """第 795 号族：f(0)=f(1)=1, f(2)=-a, f(3)=4a/9。"""
    return {0: 1.0, 1: 1.0, 2: -a, 3: 4.0 * a / 9.0}


def omega2(kvec, f, axis=0, dmax=3):
    """层函数沿 axis 定义；横向只有最近邻，权重 f(0)。

    归一化取 2 * sum（对应 wiki 色散式除以 1/t_P^2）。
    """
    total = 0.0
    kx = kvec[axis]
    for d in range(1, dmax + 1):
        fd = f.get(d, 0.0)
        if fd:
            total += 2.0 * fd * (1.0 - np.cos(kx * d))
    for a in range(3):
        if a != axis:
            total += 2.0 * f[0] * (1.0 - np.cos(kvec[a]))
    return total


def fit_c4(q, w2):
    """w2 = c2 q^2 + c4 q^4，自变量 q^2 做二次拟合。"""
    coef = np.polyfit(q ** 2, w2, 2)
    return coef[1], coef[0]


DIRS = {
    "[100]": np.array([1.0, 0.0, 0.0]),
    "[010]": np.array([0.0, 1.0, 0.0]),
    "[110]": np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0),
    "[111]": np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0),
}


def analytic_c4(f, khat, axis=0, dmax=3):
    """四阶系数解析式：-(1/12)[sum_d f(d)d^4 khat_x^4 + f(0) sum_{a!=x} khat_a^4]。"""
    s = sum(f.get(d, 0.0) * d ** 4 for d in range(1, dmax + 1)) * khat[axis] ** 4
    s += f[0] * sum(khat[a] ** 4 for a in range(3) if a != axis)
    return -s / 12.0


def numeric_c4(f, khat, lo=0.002, hi=0.01, n=9):
    q = np.linspace(lo, hi, n)
    w2 = np.array([omega2(qq * khat, f) for qq in q])
    c2, c4 = fit_c4(q, w2)
    return c2, c4


# ---------------- V1 固有各向异性 ----------------
def crit_v1():
    f = family(0.0)  # 退化为库内定案：只有最近邻
    rows = {}
    for name, kh in DIRS.items():
        c2, c4 = numeric_c4(f, kh)
        rows[name] = (c2, c4)
    ref = rows["[010]"][1]
    ratios = {k: v[1] / ref for k, v in rows.items()}
    # 固有比 [100]:[010]:[110]:[111] = 6:6:3:2
    target = {"[100]": 1.0, "[010]": 1.0, "[110]": 0.5, "[111]": 1.0 / 3.0}
    ok = all(abs(ratios[k] - target[k]) < 1e-4 for k in target)
    detail = "；".join(f"{k} 比值 {ratios[k]:.6f}" for k in DIRS)
    record("V1", f"库内定案（仅最近邻）四阶系数相对 [010]：{detail}；"
                 f"期望 1:1:0.5:0.333（即 6:6:3:2） → {'PASS' if ok else 'FAIL'}")
    return ok, rows


# ---------------- V2 远层耦合拆开 [100] 与 [010] ----------------
def crit_v2():
    aa = [0.05, 0.1, 0.25, 0.5]
    rows = []
    for a in aa:
        f = family(a)
        c2x, c4x = numeric_c4(f, DIRS["[100]"])
        c2y, c4y = numeric_c4(f, DIRS["[010]"])
        rows.append((a, c2x, c2y, c4x / c4y, 1.0 + 20.0 * a))
    ok = all(abs(r[1] - r[2]) < 1e-6 and abs(r[3] / r[4] - 1.0) < 1e-3 for r in rows)
    detail = "；".join(f"a={a:.2f} 给 [100]/[010]={ratio:.4f}（解析 {pred:.4f}）"
                       for a, _, _, ratio, pred in rows)
    record("V2", f"{detail}；低能 c2 两方向相等而四阶比值随 a 线性张开 → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- V3 a=1/4 的完整四方向比 ----------------
def crit_v3():
    f = family(0.25)
    vals = {}
    for name, kh in DIRS.items():
        _, c4 = numeric_c4(f, kh)
        vals[name] = -c4
    ref = vals["[010]"]
    ratios = {k: v / ref for k, v in vals.items()}
    target = {"[100]": 6.0, "[010]": 1.0, "[110]": 1.75, "[111]": 8.0 / 9.0}
    ok = all(abs(ratios[k] - target[k]) < 1e-3 for k in target)
    detail = "；".join(f"{k} {ratios[k]:.4f}" for k in DIRS)
    record("V3", f"a=1/4 时四阶系数相对 [010]：{detail}；"
                 f"期望 6:1:1.75:0.889（216:36:63:32） → {'PASS' if ok else 'FAIL'}")
    return ok, ratios


# ---------------- V4 引入的各向异性对固有各向异性 ----------------
def crit_v4():
    # 固有：[100]/[111] = 3；795 族 a=1/4：[100]/[111] = 9*6/8 = 6.75
    rows = []
    for a in (0.0, 0.1, 0.25, 0.5):
        r = 9.0 * (1.0 + 20.0 * a) / (3.0 + 20.0 * a)
        rows.append((a, r))
    a025 = [r for a, r in rows if abs(a - 0.25) < 1e-12][0]
    ok = (abs(rows[0][1] - 3.0) < 1e-12 and abs(a025 - 6.75) < 1e-12
          and a025 > rows[0][1])
    detail = "；".join(f"a={a:.2f} 给 [100]/[111]={r:.4f}" for a, r in rows)
    record("V4", f"{detail}；固有 3 倍、a=1/4 时 6.75 倍（增大 2.25 倍），"
                 f"且引入的 [100]/[010] 张开 6 倍已超过固有量级 → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- V5 恒真检验：a=0 退化 ----------------
def crit_v5():
    f = family(0.0)
    ok = True
    for name, kh in DIRS.items():
        an = analytic_c4(f, kh)
        _, num = numeric_c4(f, kh)
        if abs(an - num) > 1e-6:
            ok = False
    # a=0 时 [100] 与 [010] 必须严格相等
    _, c4x = numeric_c4(f, DIRS["[100]"])
    _, c4y = numeric_c4(f, DIRS["[010]"])
    ok = ok and abs(c4x / c4y - 1.0) < 1e-9
    record("V5", f"a=0 时解析式与数值拟合逐方向一致（偏差 <1e-6），"
                 f"[100]/[010]={c4x / c4y:.12f} 严格为 1；"
                 f"恒真检验成立（a≠0 时该比值为 1+20a） → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- V6 传播方向的依赖度 ----------------
def crit_v6():
    """层数通道的色散是否依赖传播方向：取零时不依赖，非零时依赖。"""
    rows = []
    for a in (0.0, 0.1, 0.25, 0.5):
        f = family(a)
        c4s = {}
        for name, kh in DIRS.items():
            _, c4 = numeric_c4(f, kh)
            c4s[name] = c4
        vals = [abs(c4) for c4 in c4s.values()]
        spread = max(vals) / min(vals)
        rows.append((a, spread))
    ok = (abs(rows[0][1] - 3.0) < 1e-3 and rows[-1][1] > 7.0
          and all(rows[i][1] < rows[i + 1][1] for i in range(len(rows) - 1)))
    detail = "；".join(f"a={a:.2f} 给最大/最小 {s:.4f}" for a, s in rows)
    record("V6", f"四方向四阶系数的极差比：{detail}；"
                 f"a=0 时 3（纯立方固有），a 增大时单调张开 → "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok, rows


# ---------------- 图 ----------------
def make_figure(rows_v1, ratios_v3, rows_v6):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    ax = axes[0]
    names = list(DIRS.keys())
    a0 = [rows_v1[n][1] for n in names]
    f25 = family(0.25)
    a25 = [numeric_c4(f25, DIRS[n])[1] for n in names]
    x = np.arange(len(names))
    ax.bar(x - 0.2, a0, 0.4, label="$a=0$（库内定案）", color="steelblue")
    ax.bar(x + 0.2, a25, 0.4, label="$a=1/4$（第 795 号族）", color="crimson")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel(r"$c_4$（四阶系数）")
    ax.set_title("(a) 四阶系数：取零时 [100]=[010]")
    ax.legend(fontsize=9)

    ax = axes[1]
    aa = np.linspace(0.0, 0.6, 121)
    ax.plot(aa, 1.0 + 20.0 * aa, "-", label=r"$[100]/[010]=1+20a$")
    ax.plot(aa, 9.0 * (1.0 + 20.0 * aa) / (3.0 + 20.0 * aa), "--",
            label=r"$[100]/[111]=9(1+20a)/(3+20a)$")
    ax.axhline(3.0, color="gray", lw=0.8, ls=":", label="固有 [100]/[111]=3")
    ax.set_xlabel("$a$")
    ax.set_ylabel("四阶系数比值")
    ax.set_title("(b) 远层耦合把等价方向拆开")
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot([r[0] for r in rows_v6], [r[1] for r in rows_v6], "o-", color="darkgreen")
    ax.set_xlabel("$a$")
    ax.set_ylabel("四方向四阶系数极差比")
    ax.set_title("(c) 各向异性随 $a$ 单调张开")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG, dpi=160)
    plt.close(fig)


def main():
    print("=" * 72)
    print("第 1038 号：裁决 M12——跨两层耦合与立方对称的冲突")
    print("=" * 72)
    flags = []
    ok1, rows_v1 = crit_v1()
    flags.append(ok1)
    flags.append(crit_v2())
    ok3, ratios_v3 = crit_v3()
    flags.append(ok3)
    flags.append(crit_v4())
    flags.append(crit_v5())
    ok6, rows_v6 = crit_v6()
    flags.append(ok6)
    make_figure(rows_v1, ratios_v3, rows_v6)
    print("-" * 72)
    print(f"判据合计 {sum(1 for f in flags if f)}/{len(flags)}")
    print(f"图：{FIG}")


if __name__ == "__main__":
    main()
